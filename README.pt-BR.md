# MOV to 3D

**Transforme um vídeo comum (MOV, MP4 ou M4V) em uma cena 3D editável: câmera, objetos, pessoas, mãos e rostos. Roda no seu Mac, e agentes de IA também podem usar.**

![Pontos rastreados no vídeo, ao lado da cena 3D](docs/images/tracking.gif)

[English](README.md)

## O que faz

- **Câmera:** encontra o caminho e a lente da câmera e monta uma nuvem de pontos da cena.
- **Objetos pelo nome:** escreva `cup` ou `red car`, ou marque uma superfície ou um ponto. Na linha de comando, use nomes em inglês.
- **Pessoas:** rosto, mãos, juntas e malha do corpo inteiro.
- **Cena 3D em movimento:** cria os gaussians (pontos coloridos e macios que refazem a aparência da cena).
- **Blender:** salva um `.blend` editável com câmera, rastreios, corpo e gaussians.
- **Resultado honesto:** cada quadro informa se a posição foi medida, detectada, estimada ou se está ausente.

## Como começar

É preciso um Mac com chip Apple, [uv](https://docs.astral.sh/uv/getting-started/installation/) e cerca de 10 GB livres. O Blender 4.4 ou mais novo é opcional.

```bash
git clone https://github.com/davisoare55/mov-to-3d.git
cd mov-to-3d
scripts/setup.sh
```

Leia as licenças dos modelos em [THIRD_PARTY.md](THIRD_PARTY.md) e depois:

```bash
uv run mov-to-3d models --accept-licenses
app/build.sh
open "app/MOV to 3D.app"
```

## Agentes de IA

O projeto traz um servidor MCP local, sem porta de rede. O agente só lê vídeos das pastas que você liberar. Há também uma [skill](skills/mov-to-3d/SKILL.md) pronta, que ensina o passo a passo ao agente. Veja a configuração em [docs/agents.md](docs/agents.md).

## Limites

- Uma câmera só não mede tamanho real. A escala é estimada.
- A distância de objetos em movimento pode errar bastante, mesmo quando o rastreio na imagem está certo. No vídeo de demonstração, o copo ficou cerca de 55 cm fora do lugar em 3D, e a câmera, 0,09 cm.
- Até 600 quadros por vez.

## Privacidade e licença

Seus vídeos ficam no seu Mac, sem conta, telemetria ou envio. O código é [GPL-3.0-or-later](LICENSE). Os modelos têm licenças próprias e não vêm junto.
