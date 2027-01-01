# MOV.3D

**[Windows 11 · EXE](https://github.com/davisoare55/mov-to-3d/releases/download/windows-build-7/MOV3D-Setup.exe)**  |  **[Mac Apple silicon · DMG](https://github.com/davisoare55/mov-to-3d/releases/download/mac-build-7/MOV.3D-Mac-arm64.dmg)**  |  **[Código-fonte · ZIP](https://github.com/davisoare55/mov-to-3d/releases/download/mac-build-7/mov-to-3d.zip)**

Rastreamento local de câmera, corpo e objetos a partir de um vídeo. Mac e Windows exportam para Blender, After Effects e Fusion. O app de Windows ainda não tem assinatura digital.

**Mac Build 7** requer chip Apple e macOS 15 ou posterior. Abra o DMG e arraste MOV.3D para Aplicativos. A primeira configuração baixa dependências. Os modelos exigem aceite separado. Para usar várias câmeras, instale FFmpeg e ffprobe pelo Homebrew. Esta versão tem assinatura ad hoc e não foi notarizada pela Apple.

## Demos

[![Cena completa](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/01-Completa.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/01-Completa.mp4)

Abra cada prévia em MP4. A trajetória da bola inclui posições estimadas. [Mixkit](https://mixkit.co/free-stock-video/man-bouncing-a-basketball-ball-2272/)

### Rotação da lata em 3D

[![Rotação da lata em 3D](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/06-Lata.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/06-Lata.mp4)

| Original e Gaussian 4D | Rastreamento do objeto |
|---|---|
| [![Original e Gaussian 4D](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/02-Comparacao.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/02-Comparacao.mp4) | [![Rastreamento do objeto](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/03-Objeto.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/03-Objeto.mp4) |
| **Gaussian 4D em órbita** | **Trajetória da câmera** |
| [![Gaussian 4D em órbita](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/04-Gaussian.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/04-Gaussian.mp4) | [![Trajetória da câmera](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/05-Camera.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/05-Camera.mp4) |

[English](README.md) · [Comandos](docs/cli.md) · [Agentes de IA](docs/agents.md) · [Segurança](SECURITY.md)

A demonstração usa um [vídeo sintético de 90 quadros](examples/demo.mp4). Veja [os limites de precisão](#limites) antes de usar as distâncias em uma composição.

## Exportação para editores

Escolha **Exportar para Fusion do Resolve…** no Mac para gerar um arquivo `.setting` com trajetórias 2D editáveis e curva de visibilidade. Alinhe o início do trecho rastreado ao quadro 0. Quadros sem observação têm visibilidade zero. O Blender recebe a cena 3D completa.

### After Effects

Rastreie a câmera e escolha **Exportar tracking para After Effects…**. No After Effects, abra **Arquivo → Scripts → Executar arquivo de script…** e selecione o JSX gerado. Mantenha o vídeo original disponível. O script inclui o caminho local do vídeo. Execute apenas scripts de confiança.

A composição inclui vídeo, câmera e zoom animados, além de nulos 3D para pontos e objetos, inclusive com trajetórias parciais. Marcadores indicam mudanças de estado do rastreio. A escala é estimada. Para malhas e gaussianos, use o Blender.

## Windows

Baixe o **MOV3D-Setup.exe** (cerca de 450 MB) e abra. Ele precisa do Windows 11 de 64 bits, deixa você escolher a pasta de instalação (o padrão é Arquivos de Programas) e não baixa nada. Para remover, use Configurações > Aplicativos > Aplicativos instalados. Como o app não tem assinatura, o SmartScreen pode avisar. Escolha **Mais informações → Executar assim mesmo** somente se o arquivo veio da página de versões deste projeto.

- **Rastreia** a câmera no vídeo inteiro ou num trecho, objetos (garrafas, latas, bolas e caixas), superfícies planas como telas e placas, rosto, mãos e corpo.
- **Mapas de profundidade e de normais** usam modelos opcionais, baixados dentro do app. Os de normais, para reiluminar, ainda podem tremer.
- **Projetos** guardam cada plano em um arquivo `.mov3d`, com desfazer e refazer.
- **Cada ferramenta funciona sozinha.** Não é preciso rastrear a câmera antes.
- **Exporta** para After Effects (com wireframe opcional), Blender e Fusion. Superfícies, profundidade e normais vão só para o After Effects. A exportação para o Fusion é experimental e ainda não foi testada dentro do Fusion ou do Resolve.
- **Em português e inglês**, com manual dentro do app.

Ele usa um rastreador próprio. Busca de objetos pelo nome, malha completa do corpo e gaussians não estão disponíveis no Windows. Quadros sem medida ficam vazios, posições estimadas são marcadas e a escala é estimada.

## O que faz

- **Câmera:** encontra o caminho e a lente da câmera e monta uma nuvem de pontos da cena.
- **Objetos pelo nome:** escreva `cup` ou `red car`, ou marque uma superfície ou um ponto. Na linha de comando, use nomes em inglês.
- **Pessoas:** rosto, mãos, juntas e malha do corpo inteiro.
- **Cena 3D em movimento:** cria os gaussians (pontos coloridos e macios que refazem a aparência da cena).
- **Blender:** salva um `.blend` editável com câmera, rastreios, corpo e gaussians.
- **Resultado honesto:** cada quadro informa se a posição foi medida, detectada, estimada ou se está ausente.

## Como começar

Para compilar o app do Mac, use um Mac com chip Apple, macOS 15 ou posterior, ferramentas de linha de comando da Apple, [uv](https://docs.astral.sh/uv/getting-started/installation/) e cerca de 10 GB livres. O Blender 4.4 ou mais novo é opcional.

```bash
git clone https://github.com/davisoare55/mov-to-3d.git
cd mov-to-3d
scripts/setup.sh
```

### Teste sem baixar os modelos

O primeiro comando mostra o resultado salvo. Procure `Camera` e `Cup_1`, ambos com 90 quadros medidos. Com o Blender instalado, o segundo cria uma cena editável.

```bash
uv run mov-to-3d summary examples/demo.areas.json
uv run mov-to-3d blender examples/demo.mp4 examples/demo.areas.json preview.blend
```

### Rastreie um vídeo

Leia as [licenças dos modelos](THIRD_PARTY.md). Se concordar, baixe os modelos e confira a instalação. O último comando rastreia o copo do exemplo.

```bash
uv run mov-to-3d models --accept-licenses
uv run mov-to-3d doctor
uv run mov-to-3d track examples/demo.mp4 demo.json --names cup
```

### App do Mac

Para compilar, instale as ferramentas de linha de comando da Apple (`xcode-select --install`).

```bash
app/build.sh
open "app/MOV to 3D.app"
```

## Agentes de IA

O projeto traz um servidor MCP local, sem porta de rede. O agente só lê vídeos das pastas que você liberar. Há também uma [skill](skills/mov-to-3d/SKILL.md) pronta, que ensina o passo a passo ao agente. Veja a configuração em [docs/agents.md](docs/agents.md).

Para testar, libere apenas a pasta `examples` e peça ao agente que inspecione `demo.mp4` sem rastrear nem baixar modelos. O resultado esperado é **960 × 540, 30 fps e 90 quadros**.

## Limites

- Uma câmera só não mede tamanho real. A escala é estimada.
- A distância de objetos em movimento pode errar bastante, mesmo quando o rastreio na imagem está certo. No vídeo de demonstração, o copo ficou cerca de 55 cm fora do lugar em 3D, e o erro mediano da câmera foi de 0,09 cm.
- A duração depende da memória disponível.

## Privacidade e licença

O MOV to 3D processa os vídeos no Mac, sem conta, telemetria ou envio de imagens. Confira a privacidade do seu cliente de IA, que pode enviar nomes de arquivos e registros ao provedor. O código é [GPL-3.0-or-later](LICENSE). Os modelos têm licenças próprias e não vêm junto.

[Relate problemas ou sugira melhorias](https://github.com/davisoare55/mov-to-3d/issues/new/choose). Para falhas de segurança, use o [canal privado](SECURITY.md). Veja também o [guia de contribuição](CONTRIBUTING.md) e a [lista de evidências da OpenSSF](docs/best-practices.md).

## Apoie o MOV.3D

O MOV.3D é gratuito e de código aberto. [Entre grátis na comunidade do Patreon](https://www.patreon.com/c/emontagem). Você pode apoiar o desenvolvimento assinando o [LETR Pro](https://apps.apple.com/br/app/letr-legendas-animadas/id6771157732), meu app de legendas animadas. Também pode [relatar um problema](https://github.com/davisoare55/mov-to-3d/issues) ou contribuir com código.
