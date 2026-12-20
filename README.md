# I-FGMP: Factorized Gated Message Passing for Efficient LDPC Decoding

This repository provides the official implementation of "I-FGMP: Factorized Gated Message Passing for Efficient LDPC Decoding" (ICLR 2027).

Paper link: [OpenReview](https://openreview.net/forum?id=2aNaaxtGMB).

## Installation

Use Python 3.10.18, NumPy 2.0.1, and PyTorch 2.5.1:

```bash
conda create -n IFGMPenv python=3.10.18 pip -y
conda activate IFGMPenv
python -m pip install -r requirements.txt
```

## Running the code

Train I-FGMP-12 or I-FGMP-Scale on the (121,60) LDPC code:

```bash
python Main.py --mode train --variant ifgmp12 --code LDPC_N121_K60
python Main.py --mode train --variant scale --code LDPC_N121_K60
```

Test a saved checkpoint (replace the example path with your training output):

```bash
python Main.py --mode test --checkpoint outputs/example/best_model.pth
# Optional test-time scaling for an I-FGMP-Scale checkpoint:
python Main.py --mode test --checkpoint outputs/example/best_model.pth --steps 30 60 100 200
```

Checkpoints store the code, model width, and variant. Test results are saved as CSV files under `outputs/`.
I-FGMP-12 reports the final output; I-FGMP-Scale also reports the first zero-syndrome output within each budget. The complete trajectory is computed before selecting this output.
Testing uses importance sampling above 5 dB with a 0.5 dB proposal offset; add `--no_importance_sampling` for direct sampling.

The same commands work through `bash run.sh` in place of `python Main.py`.

## Code arguments

```text
--code                     code name; see python Main.py --help
--variant                  ifgmp12 or scale
--d_model                  hidden dimension (default: 128)
--epochs                   training epochs (default: 1000)
--batch_size               training batch size (default: 128)
--train_batches_per_epoch  batches per epoch (default: 1000)
--device                   auto, cpu, or cuda:0
--steps                    test iteration budgets
```

The code database contains the 11 LDPC codes used in the paper, including its appendices.

## Citation

```bibtex
@inproceedings{Yang2027IFGMP,
  title={I-FGMP: Factorized Gated Message Passing for Efficient LDPC Decoding},
  author={Huiyuan Yang and Yuhan Wang and Ying-Jun Angela Zhang},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=2aNaaxtGMB}
}
```

## License

Available for non-commercial research purposes only. See [LICENSE](LICENSE).

## Acknowledgement

This implementation is based in part on [CrossMPT](https://github.com/iil-postech/crossmpt), with code organization following [EfficientMPT](https://github.com/iil-postech/efficientmpt).
Parity-check matrices are from the [Database of Channel Codes and ML Simulation Results](https://www.rptu.de/channel-codes).
