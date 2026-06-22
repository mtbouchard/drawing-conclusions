# Drawing Conclusions

### Representation or Reasoning in New Yorker Caption Matching

**Matthew T. Bouchard** · Stanford CS231N (Deep Learning for Computer Vision) · Final Project, 2026

[**Project page**](https://mtbouchard.github.io/drawing-conclusions/) · [**Paper (PDF)**](docs/static/pdfs/drawing_conclusions.pdf) · [**Poster (PDF)**](docs/static/pdfs/drawing_conclusions_poster.pdf) · [**Dataset**](https://huggingface.co/datasets/jmhessel/newyorker_caption_contest)

---

Is accuracy on New Yorker **caption matching** bottlenecked by *representation* (how faithfully
an encoder embeds cartoons and captions) or by *reasoning* (working out why a caption resolves
the scene)? We run a controlled ablation of the representation-side levers — fine-tuning, larger
re-pretrained backbones (LAION ViT-H/14), stronger alignment (SigLIP 2), finer scoring (MaxSim),
gated cross-attention enrichment, and even a Gemini-grade multimodal embedding used zero-shot —
and find none reliably breaks the **~61–62% band**, while reasoning-capable frontier models
approach **~94%, the human-expert level**. Because those frontier systems change encoder,
scoring, and scale at once, we treat them as an upper-bound probe rather than a controlled
ablation.

![Decomposition: representation reaches the ceiling; reasoning breaks it](figures/F1_decomposition.png)

## Headline results (matching test split, n = 528)

| System | Test acc. | What it isolates |
|---|---:|---|
| Random | 20.0% | chance |
| Text-only (DistilBERT, no image) | 48.7% | language prior |
| CLIP cosine (zero-shot) | 48.7% | weak literal representation |
| Our cross-attention (image / dual / early-proj) | 58.3 / 59.3 / 60.4% | tied with cosine (McNemar) |
| CLIP ViT-L/14 fine-tuned (Hessel repro @336) | 61.2% | **representation ceiling** |
| Gemini Embedding 2 (zero-shot) | 61.2% | **representation ceiling** |
| + training-free reasoning fusion | 64.6% | reasoning step helps, then saturates |
| GPT-5 (direct) | 87.9% | frontier (reasoning + scale) |
| **Gemini 3.5 Flash** | **93.6%** | **frontier (reasoning + scale)** |
| Human expert (Zhang et al.) | 94.3% | imported human anchor |

**Refining representation buys ~+12pp, then saturates;** frontier systems close most of the rest
to ~94%, but they change encoder, scoring, and scale at once, so we read that jump as a bundle
(an upper bound), not reasoning in isolation. Leakage controls (blank / shuffle → chance) show
the frontier score depends on genuinely seeing the cartoon; we still cannot fully exclude some
recognition, hence the upper-bound reading.

## Task & data

New Yorker Caption Contest, `matching` config (Hessel et al., ACL 2023 Best Paper): given a
cartoon and five candidate captions, pick the one that ran with it. The four distractors are
real winning captions from *other* contests, so surface fluency is useless. 9,792 train /
531 val / 528 test instances — but only ~700 unique cartoons, so every trainable head overfits
(train → 100% in 2 epochs); this motivated the pivot to zero-shot and reasoning methods.

## Repository layout

```
.
├── cs231n_v31.py … cs231n_v40_qwen_embed.py   # training / eval scripts (all reported results)
├── frontier_eval.py                            # frontier-model ceiling harness (Claude / GPT / Gemini)
├── cv_utils.py, plotting_v2.py                 # shared utilities
├── analyze_pairwise.py, make_error_table.py    # paired McNemar + error analysis
├── make_figures.py, make_*_diagram*.py         # figure + architecture-diagram generators
├── requirements.txt, setup_runpod*.sh
├── figures/                                    # publication figures F1–F10
└── docs/                                        # GitHub Pages project page + paper/poster PDFs
```

| Script | Method |
|---|---|
| `cs231n_v31/32/33.py` | custom CLIP cross-attention matchers (image-only / dual / early-projection) |
| `cs231n_v34_siglip.py` | SigLIP 2 zero-shot |
| `cs231n_v35_clip_repro.py` | Hessel CLIP fine-tune replication + non-reasoning sweep |
| `cs231n_v38_reason.py` | training-free reasoning arm (LLM caption expansion + late fusion) |
| `cs231n_v39_gemini_embed.py` | Gemini Embedding 2 zero-shot matching (+ reasoning stacking) |
| `cs231n_v40_qwen_embed.py` | open multimodal embedder (GME-Qwen2-VL) |
| `frontier_eval.py` | GPT-5 / Gemini / Claude direct + CoT + blank/shuffle leakage controls |

## Reproduce

```bash
pip install -r requirements.txt

python cs231n_v35_clip_repro.py            # CLIP fine-tune replication (~61%)
python cs231n_v39_gemini_embed.py          # Gemini Embedding 2 zero-shot
python frontier_eval.py --provider gemini  # frontier ceiling (needs GEMINI_API_KEY)
python make_figures.py                     # regenerate figures F1–F5
```

Training scripts were run on RunPod GPUs (`setup_runpod*.sh` bootstraps the environment).
`frontier_eval.py` needs `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` exported.
The dataset downloads automatically from the Hugging Face Hub on first run. Model checkpoints
and large embedding caches are regenerated by re-running the scripts.

## Citation

```bibtex
@misc{bouchard2026drawingconclusions,
  title  = {Drawing Conclusions: Representation or Reasoning
            in New Yorker Caption Matching},
  author = {Bouchard, Matthew T.},
  year   = {2026},
  note   = {Stanford CS231N Final Project},
  howpublished = {\url{https://github.com/mtbouchard/drawing-conclusions}}
}
```

## Acknowledgements

Dataset: [New Yorker Caption Contest](https://huggingface.co/datasets/jmhessel/newyorker_caption_contest)
(Hessel et al., ACL 2023). Human-expert ceiling from Zhang et al., NeurIPS 2024. The CoT-matching
scaffold is adapted from Cao & Young (CS231N 2024).

## License

Code released under the [MIT License](LICENSE). The paper, poster, and figures are © 2026
Matthew Bouchard. The underlying dataset and cartoons remain © Condé Nast / their respective
owners and are used here for academic research only.
