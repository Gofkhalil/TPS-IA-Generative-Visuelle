# IA générative visuelle — Travaux pratiques

**Réalisé par RAFIK MOHAMED KHALIL**

Huit notebooks PyTorch en français, associés aux huit énoncés du cours. Les TP GAN et StyleGAN sont regroupés dans le même dossier.

**Exécution vérifiée le 18 décembre 2026.** Les huit notebooks ont été exécutés sur la RTX 5070 Ti Laptop GPU, avec 43 cellules de code et 105 figures enregistrées. Aucune erreur d'exécution n'a été relevée.

| Dossier | Contenu |
| --- | --- |
| [TP01_Introduction](TP01_Introduction) | Bernoulli, gaussiennes, EM, ACP et modèles autorégressifs |
| [TP02_AE_VAE_CVAE_PixelCNN](TP02_AE_VAE_CVAE_PixelCNN) | AE dense et convolutif, débruitage, VAE, CVAE et PixelCNN |
| [TP03_GAN_StyleGAN](TP03_GAN_StyleGAN) | GAN, DCGAN, conditionnement, Mini-StyleGAN et espace latent |
| [TP04_DDPM](TP04_DDPM) | Diffusion directe, U-Net temporel et sampling DDPM |
| [TP05_DDIM_Score](TP05_DDIM_Score) | DDIM, inversion, score matching, VE-SDE et ODE |
| [TP06_Diffusion_Latente](TP06_Diffusion_Latente) | VAE spatial, CLIP, cross-attention, CFG et Stable Diffusion |
| [TP07_Diffusion3D_GAN3D](TP07_Diffusion3D_GAN3D) | ModelNet10, GAN/diffusion 3D, Chamfer, MMD, COV et 1-NNA |

## Environnement Windows / NVIDIA

- Python 3.12
- PyTorch 2.8.0 avec CUDA 12.8
- NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12 Go de mémoire vidéo

Les instructions d'installation des dépendances figurent en tête du [notebook TP01](TP01_Introduction/TP01_Introduction.ipynb).

Lancer Jupyter dans l'environnement virtuel depuis PowerShell.

```powershell
.\.venv\Scripts\python.exe -m notebook
```

Sélectionner le noyau **Python (IA generative CUDA)** et exécuter les cellules du notebook. Le TP DDIM utilise le checkpoint produit par le TP DDPM.

Le profil pédagogique utilise des sous-ensembles de données et des durées d'entraînement adaptées à un ordinateur portable. Le profil complet est accessible en définissant la variable `TP_FULL=1` avant de démarrer Jupyter.

Les courbes et images générées sont enregistrées dans les notebooks. Les jeux de données et les poids entraînés sont stockés localement dans `data/` et `checkpoints/`.

## Sources de données et modèles

- [MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- [ModelNet10](https://modelnet.cs.princeton.edu/)
- [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
