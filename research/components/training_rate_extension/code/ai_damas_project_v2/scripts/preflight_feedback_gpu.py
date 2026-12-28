"""Numerical CPU/GPU and paired-refinement checks before formal development."""
import copy
import json
from unittest.mock import patch
import numpy as np
import torch
import feedback_gpu_common as c
import evaluate_feedback_gpu as ev


def main():
    p=c.load_protocol()
    c.setup('cuda')
    args=c.args_for(p,99003,'cpu')
    grid,mic,points=c.engine.make_geometry(args)
    source=c.basic_batch(args,grid,mic,points,np.random.default_rng(99003),2)
    cpu=c.features(source,'cpu')
    gpu={k:v.cuda() for k,v in cpu.items()}
    cpu_inputs=c.fista_inputs(cpu)
    gpu_inputs=tuple(v.cuda() for v in cpu_inputs)
    checks={}
    models={}
    for kind in c.KINDS:
        cm=c.make_model(kind,args,grid,99003)
        gm=copy.deepcopy(cm).cuda()
        with patch('torch.cuda.is_available',return_value=False):
            cr,_,_=c.output(cm,kind,cpu,cpu_inputs)
            cl=c.loss_for(cm,kind,cpu,cpu_inputs)
            cl.backward()
        gr,_,_=c.output(gm,kind,gpu,gpu_inputs)
        gl=c.loss_for(gm,kind,gpu,gpu_inputs)
        gl.backward()
        torch.testing.assert_close(gr.cpu(),cr,rtol=2e-4,atol=2e-5)
        torch.testing.assert_close(gl.cpu(),cl,rtol=2e-4,atol=2e-5)
        errors=[]
        for cp,gp in zip(cm.parameters(),gm.parameters()):
            if cp.grad is not None:
                torch.testing.assert_close(gp.grad.cpu(),cp.grad,rtol=2e-3,atol=2e-4)
                errors.append(float((gp.grad.cpu()-cp.grad).abs().max()))
        checks[kind]=dict(output_max_error=float((gr.cpu()-cr).abs().max()),
                          loss_error=float((gl.cpu()-cl).abs()),gradient_max_error=max(errors))
        models[f'{kind}/analytic/0.001']=gm
    mini=copy.deepcopy(p)
    mini['refinement']['updates']=[0,2]
    rows,maps=ev.assess(models,gpu,mini)
    if len(rows)!=11 or len(maps)!=11:
        raise ValueError('Wrong endpoint coverage')
    # Numerical validation uses a reserved pilot seed, never a development/evaluation seed.
    receipt=dict(passed=True,checks=checks,endpoint_rows=len(rows),torch=torch.__version__,
                 device=torch.cuda.get_device_name(),protocol_candidate_sha256=c.sha(c.PROTOCOL),
                 tolerance=dict(output_rtol=2e-4,output_atol=2e-5,gradient_rtol=2e-3,gradient_atol=2e-4))
    c.new_json(c.PACKAGE/'evidence/feedback_gpu_preflight_v1.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
