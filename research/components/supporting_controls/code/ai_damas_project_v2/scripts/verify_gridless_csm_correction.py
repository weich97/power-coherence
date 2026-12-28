"""Independently evaluate saved continuous sources, without rerunning a solver."""
import copy
import json
import numpy as np
import torch

import correct_gridless_csm_evaluation as correction


def numpy_prediction(microphones, positions, powers, frequency, sound_speed):
    distance = np.linalg.norm(microphones[:, None, :] - positions[None, :, :], axis=-1)
    steering = np.exp(-2j * np.pi * frequency * distance / sound_speed) / distance
    steering /= np.linalg.norm(steering, axis=0, keepdims=True)
    return (steering * powers[None, :]) @ steering.conj().T


def main():
    plan, protocol, _ = correction.checked_plan()
    torch.set_num_threads(1)
    maximum = 0.0
    replay_maximum = 0.0
    count = 0
    for seed in plan["seeds"]:
        record = correction.load(correction.OUT / f"seed_{seed}.json")
        args = correction.old.base.build_args(protocol, seed, "cpu")
        grid, circular_mics, grid_t = correction.old.base.engine.make_geometry(args)
        for stream in protocol["confirmatory_streams"]:
            current = copy.deepcopy(args)
            current.eval_seed_shift = int(stream["eval_seed_shift"])
            current.eval_per_case = int(stream["eval_per_case"])
            microphones, stream_grid = correction.old.base.geometry_for_stream(stream, current, grid, circular_mics, grid_t)
            batches = correction.old.base.engine.fixed_eval_batches(current, grid, microphones, stream_grid)
            for block in record["streams"][stream["name"]]["families"]:
                batch = batches[block["case"]]
                assert correction.old._tensor_digest(batch["Cs"], batch["Hs"], batch["target_power"]) == block["observation_sha256"]
                for key, delta in block["max_discrepancies"].items():
                    if key != "independent_full_residual":
                        replay_maximum = max(replay_maximum, delta)
                for i, fit in enumerate(block["continuous_source_fits"]):
                    prediction = numpy_prediction(batch["mics"][i].numpy().astype(np.float64),
                        np.array(fit["positions"]), np.array(fit["powers"]),
                        float(batch["frequency_hz"][i]), float(current.speed_of_sound))
                    score = correction.full_residual_numpy(batch["Cs"][i].numpy(), prediction)
                    maximum = max(maximum, abs(score - block["full_csm_residual"][i]))
                    count += 1
    assert count == 1536
    assert maximum < 1e-5, maximum
    assert replay_maximum <= plan["replay_absolute_tolerance"]
    output = {"observations": count, "max_full_residual_difference_numpy_steering": maximum,
              "max_original_metric_replay_difference": replay_maximum,
              "scope": "separate NumPy steering and residual implementation, not a third-party audit",
              "correction_protocol_sha256": correction.digest(correction.PLAN)}
    correction.write_new(correction.PACKAGE / "evidence/gridless_full_csm_correction_verification.json", output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
