# GitRepoReco Encoder

Service de vectorisation de **RepoReco** basé sur `intfloat/multilingual-e5-base`.
Il encode les dépôts nouveaux ou modifiés et écrit directement leurs vecteurs dans
`embedding.repo_embeddings`.

## Accélération Intel GPU

L'image utilise PyTorch XPU pour les GPU Intel Arc Alchemist/DG2, dont l'Arc Pro A60.
Les paramètres par défaut ciblent une carte de 12 Go :

- périphérique PyTorch : `xpu`
- précision : FP16
- lot d'encodage : 64
- longueur maximale : 512 tokens

Le modèle est téléchargé pendant le build puis utilisé hors ligne au démarrage.

## Prérequis

- GPU Intel Arc Pro A60 avec son pilote Intel installé sur l'hôte ;
- Docker Engine et Docker Compose ;
- nœuds DRM visibles dans `/dev/dri` ;
- PostgreSQL initialisé par [GitRepoSetup](https://github.com/GitRepoReco/GitRepoSetup) ;
- réseau Docker externe `gitreporeco-net`.

Le `--gpus` réservé à NVIDIA ne doit pas être utilisé. Pour Intel, Docker transmet les
nœuds `/dev/dri` et ajoute les GID `video` et `render`.

Vérifier l'hôte :

```bash
lspci -nnk | grep -A3 -E 'VGA|Display'
ls -l /dev/dri
getent group video
getent group render
```

## Configuration

```bash
cp .env.example .env
export VIDEO_GID="$(getent group video | cut -d: -f3)"
export RENDER_GID="$(getent group render | cut -d: -f3)"
```

Renseigner ensuite les identifiants PostgreSQL dans `.env` et reporter les deux GID
affichés si leurs valeurs diffèrent de `44` et `992`.

L'utilisateur `embeder_user` doit avoir un accès en lecture sur le schéma `github`
et en écriture sur le schéma `embedding`.

## Build et validation XPU

Le réseau partagé doit déjà exister ; il est créé par le compose de GitRepoSetup.

```bash
docker compose build
docker compose run --rm --no-deps embedder \
  python -c "import torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.get_device_properties(0).name if torch.xpu.is_available() else 'indisponible')"
```

Le résultat doit indiquer `True` et un nom Intel Arc. Le service échoue explicitement
au démarrage si `DEVICE=xpu` est demandé mais que le GPU n'est pas accessible.

## Démarrage

```bash
docker compose up -d
docker compose logs -f embedder
```

`SYNC_INTERVAL=0` exécute une seule passe. Une valeur positive maintient le service
actif et relance une passe toutes les secondes indiquées.

## Benchmark sur l'Arc Pro A60

```bash
docker compose run --rm --no-deps embedder python -m app.bench
```

Si le test dépasse la VRAM, réduire `BATCH_SIZE` à 32 ou 16 dans `.env`. Le modèle
reste en FP16 (`HALF=1`) pour limiter l'empreinte mémoire et améliorer le débit sur
l'A-Series.

## Build CPU optionnel

```bash
docker build \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu \
  -t repo-embedder-cpu .
docker run --rm -e DEVICE=cpu repo-embedder-cpu \
  python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.xpu.is_available())"
```

## Repositories

- [Repo Recommender](https://github.com/GitRepoReco/Analyse-github)
- [Angular](https://github.com/GitRepoReco/GitRepoRecoAngular)
- [Encoder](https://github.com/GitRepoReco/GitRepoRecoEncoder)
- [Setup](https://github.com/GitRepoReco/GitRepoSetup)
- [Collector](https://github.com/GitRepoReco/GitRepoCollector)
- [.github](https://github.com/GitRepoReco/.github)

## Team

| Role | Name | Email | University Identifier |
|------|------|-------|-----------------------|
| Developer | Maelig Pesantez | maelig.pesantez.Etu@univ-lemans.fr | @e2103064 |
| Developer | Luka Cognard | Luka.Cognard.Etu@univ-lemans.fr | @s2200371 |
| Developer | Mewen Puren | Mewen.Puren.Etu@univ-lemans.fr | @s201509 |
| Supervisor | Nicolas Dugué | Nicolas.Dugue@univ-lemans.fr | LIUM, Le Mans University |
| Supervisor | Aghilas Sini | Aghilas.Sini@univ-lemans.fr | LIUM, Le Mans University |
