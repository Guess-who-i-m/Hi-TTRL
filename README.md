<div align="center">

<h1>Hi-TTRL: Regulating Consensus with Hints for Test-Time Reinforcement Learning</h1>

<p>
  Kunbin Xu,
  Xingzuo Li,
  Xuefeng Bai,
  Kehai Chen
</p>

<p>
  School of Computer Science and Technology, Harbin Institute of Technology (Shenzhen)
</p>

<p>
  <code>26B951004@stu.hit.edu.cn</code>
</p>

</div>

## 🚀 News
* **[2026/12]** The code of Hi-TTRL was released!
* **[2026/12]** Hi-TTRL is accepted by AAAI 2027 Main Conference!
* **[2026/08]** Code is under preparation.
* **[2026/08]** Hi-TTRL paper was released on [arXiv](https://arxiv.org/abs/2608.03545)!

## 💡 Overview

<p align="center">
  <img alt="Hi-TTRL framework" src="figures/method.png" />
  <i>
  Overview of the Hi-TTRL framework.
  </i>
</p>

**Hi-TTRL** is a test-time reinforcement learning framework that proactively regulates rollout **consensus strength** during the sampling stage via power-transformed prefix hints, addressing both noisy pseudo-label amplification under weak consensus and vanishing GRPO advantages under saturated consensus.

## ⚡️ Quick Start

### Environment

Our implementation is built on **VERL 0.7.1** and **vLLM 0.11.0** (with the vLLM V1 engine enabled via `VLLM_USE_V1=1` for `power_logprobs` extraction in `verl/mh-llm`).

```bash
conda create -n hittrl python=3.10 -y
conda activate hittrl

# Install PyTorch matching your CUDA version, then install vLLM 0.11.0 and dependencies
pip install vllm==0.11.0
pip install -r requirements.txt
pip install -e . --no-deps
```

### Training

Ready-to-use training and Slurm launcher scripts are provided in [`slurm_scripts/`](slurm_scripts/). Set `DATA_DIR`, `MODEL_PATH`, and `OUTPUT_ROOT` as needed, then submit a benchmark launcher:

```bash
DATA_DIR=./data \
MODEL_PATH=Qwen/Qwen2.5-Math-1.5B \
OUTPUT_ROOT=./outputs \
sbatch slurm_scripts/run_math_qwen2.5math1.5b.sh
```

## 📊 Main Results

<p align="center">
  <img alt="Main results" src="figures/main_results.png" />
</p>



## 📚 Citation

If you find our work helpful, please cite our paper:

```bibtex
@misc{xu2027hittrl,
      title={Hi-TTRL: Regulating Consensus with Hints for Test-Time Reinforcement Learning}, 
      author={Kunbin Xu and Xingzuo Li and Xuefeng Bai and Kehai Chen},
      year={2026},
      eprint={2608.03545},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.03545}, 
}
```

## 🙏 Acknowledgements

This work is based on [TTRL](https://github.com/PRIME-RL/TTRL), [VeRL](https://github.com/verl-project/verl), [Reasoning with Sampling](https://github.com/aakaran/reasoning-with-sampling) and [mh-llm](https://github.com/maxzuo/mh-llm). We sincerely thank the authors and contributors of these excellent open-source projects.
