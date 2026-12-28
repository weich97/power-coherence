"""Use the unchanged, parity-checked timing kernel for new fixed models."""
import argparse
import time_feedback_gpu_v2 as timing
timing.TIMING=timing.c.PACKAGE/'evidence/feedback_training_rate_timing_v1.json'
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true')
    if parser.parse_args().freeze:timing.freeze()
    else:timing.run()
