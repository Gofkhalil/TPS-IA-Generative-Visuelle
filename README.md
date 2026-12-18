# IA générative visuelle — Travaux pratiques

Huit notebooks PyTorch en français, associés aux huit énoncés du cours. Les TP GAN et StyleGAN sont regroupés dans le même dossier.

**Exécution vérifiée le 18 décembre 2026.** Les huit notebooks ont été exécutés sur la RTX 5070 Ti Laptop GPU, soit 43 cellules de code et 105 figures enregistrées. La vérification des notebooks ne signale aucune erreur d'exécution et `pip check` ne signale aucun conflit de dépendances.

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

Configuration locale vérifiée avec Python 3.12, PyTorch 2.8.0 et CUDA 12.8 sur une GeForce RTX 5070 Ti Laptop GPU (compute capability 12.0, 12 Go de mémoire vidéo).

Les commandes suivantes s'exécutent dans PowerShell à la racine du projet.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name ia-generative-cuda --display-name "Python (IA generative CUDA)"
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
.\.venv\Scripts\python.exe -m notebook
```

Sélectionner le noyau **Python (IA generative CUDA)** dans Jupyter ou VS Code.

## Exécuter les travaux pratiques

```powershell
.\.venv\Scripts\python.exe execute_notebooks.py
```

Le script exécute les huit notebooks dans l'ordre, conserve les sorties et indique les erreurs. Le TP DDIM recharge le poids enregistré par le TP DDPM. La commande suivante lance un TP spécifique.

```powershell
.\.venv\Scripts\python.exe execute_notebooks.py TP04
```

Le profil pédagogique par défaut utilise des sous-ensembles et des nombres d'époques adaptés à un ordinateur portable. Le TP 3D utilise deux minutes d'entraînement par modèle à budget égal, 160 formes d'apprentissage et 40 formes de test. Le profil complet augmente les budgets, le volume de données et les époques.

```powershell
$env:TP_FULL = '1'
.\.venv\Scripts\python.exe execute_notebooks.py
```

Les expériences utilisent une graine fixe et peuvent présenter de légères variations numériques ou de durée avec CUDA. Les courbes et images générées sont conservées dans les notebooks. Les jeux de données, modèles téléchargés et poids entraînés sont stockés localement dans `data/` et `checkpoints/` et sont ignorés par Git.

## Sources de données

- [MNIST via torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- [ModelNet10 — Princeton](https://modelnet.cs.princeton.edu/) ([miroir des fichiers OFF](https://huggingface.co/datasets/naderalfares/ModelNet10))
- [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)

