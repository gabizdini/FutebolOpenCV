# Replay de futebol com OpenCV e Ultralytics YOLO

Trabalho Prático 2 de Computação Gráfica, IFSULDEMINAS Campus Machado, professor Renan.

O programa lê um trecho de vídeo de futebol e gera um **replay anotado de um passe**. O replay mostra:

- jogadores com caixas e IDs;
- a bola e sua trajetória;
- a pose da perna do passador;
- o destaque do passador e do recebedor por segmentação;
- os quadros de saída e de recepção;
- a duração do passe.

O programa também gera mapas de profundidade monocular e um CSV com o resultado.

## Versões, pesos e rastreador

| Item | Valor |
| --- | --- |
| Python | 3.14 |
| `ultralytics` | 8.4.230 |
| `torch` | 2.15.0 (CPU) |
| `opencv-python` | 5.0.0 |
| Detecção e rastreamento de jogadores | `yolo26n.pt` (classe 0, pessoa), `imgsz=1280`, `conf=0.1` |
| Detecção da bola | `football-ball-detection.pt` do exemplo oficial [Roboflow Sports](https://github.com/roboflow/sports/tree/main/examples/soccer), `imgsz=1280`, `conf=0.15` |
| Pose | `yolo26n-pose.pt`, em recortes ampliados dos jogadores próximos da bola (`imgsz=320`) |
| Segmentação | `yolo26n-seg.pt`, `imgsz=1280`, `retina_masks=True` |
| Profundidade | `yolo26n-depth.pt`, `imgsz=768` |
| Rastreador | ByteTrack ([`bytetrack.yaml`](bytetrack.yaml)), `model.track(..., persist=True)` quadro a quadro, reiniciado em cada trecho |

Todos os parâmetros ficam em [`config.json`](config.json).

## Instalação

```powershell
pip install -r requirements.txt
python preparar.py
```

`preparar.py` baixa os quatro vídeos do Roboflow Soccer AI para `data/videos/` e os pesos para `models/`.

## Trechos escolhidos

| Trecho | Arquivo | Quadros (inclusivos, a partir de 0) | Uso |
| --- | --- | --- | --- |
| `ajuste` | `08fd33_0.mp4` | 475–540 | Calibrar parâmetros |
| `avaliacao` | `573e61_0.mp4` | 545–615 | Avaliar com os parâmetros congelados |

Os dois vídeos têm 1920×1080 e 25 FPS constantes. Os números de quadro são os do vídeo de origem e aparecem iguais no replay, no CSV e nas anotações.

## Execução

Trecho de ajuste:

```powershell
python main.py analisar --clipe ajuste
python main.py experimento-bola --clipe ajuste
```

Avaliação. **Anote primeiro, rode depois.**

```powershell
python anotar.py --clipe avaliacao
python main.py analisar --clipe avaliacao
python main.py avaliar --clipe avaliacao
python main.py evidencias-referencia --clipe avaliacao
```

`evidencias-referencia` gera o replay, a pose, a máscara e a profundidade usando os quadros e IDs da anotação manual. Ele foi usado porque o resultado automático da avaliação foi inconclusivo. O resultado oficial em `resultado.csv` não é alterado.

Teclas do `anotar.py`:

- `A`/`D`: quadro anterior / próximo.
- `J`/`L`: ±1 segundo.
- `S`: marca a saída. Depois, clique no passador.
- `R`: marca a recepção. Depois, clique no recebedor.
- `W`: salva em `anotacoes_manuais.csv`.

Opções:

- `--refazer` ignora o cache de observações.
- `--lento 2` gera o MP4 em câmera lenta, repetindo cada quadro.

## Saídas (`outputs/<clipe>/`)

| Arquivo | Conteúdo |
| --- | --- |
| `replay.mp4` | Replay anotado: caixas, IDs, trajetória (cheia quando detectada, pontilhada quando interpolada), pose do passador, máscaras, eventos de saída, chute e recepção, aviso de bola perdida |
| `resultado.csv` | `clipe, id_passador, id_recebedor, quadro_saida, quadro_recepcao, duracao_segundos, resultado` |
| `analise.json` | Resultado completo, quadros sem bola, parâmetros e versões |
| `observacoes.json` | Cache das detecções, IDs, bola e poses por quadro |
| `profundidade/` | Para cada momento (saída, trajeto, recepção): RGB, mapa colorido, montagem lado a lado e `tabela_profundidade.csv` |
| `figuras/pose_tres_momentos.jpg` | Preparação, chute e finalização, com a confiança de cada ponto da perna |
| `figuras/caixa_vs_mascara.jpg` | Mesmo quadro com caixa e com máscara, e a contagem de pixels extras da caixa |
| `experimento_bola.csv` | Comparação entre configurações de detecção da bola (item 5.1) |
| `avaliacao.csv` | Comparação com a anotação manual |

## Como o passe é identificado

O código está em [`replay/passe.py`](replay/passe.py).

1. **Bola por quadro.** O detector roda numa janela de 640×640 em torno da última posição e cai para o quadro inteiro se não achar nada. Entre vários candidatos, vence o de maior confiança, penalizado pela distância à última posição. Lacunas de até 4 quadros são interpoladas e marcadas como *estimadas*.
2. **Distância bola–pé.** É medida até o tornozelo da pose, ou até o centro da base da caixa quando a pose não está disponível, e dividida pela altura do jogador.
3. **Saída.** É o primeiro quadro em que a bola, que estava a no máximo 0,45 altura do pé de um jogador no quadro anterior, passa a se afastar dele: acima de 0,45 no quadro atual, acima de 0,7 no seguinte e com velocidade mínima. A pose confirma o chute pelo movimento de joelho e tornozelo em relação ao quadril. O quadro de maior movimento é marcado como *chute*.
4. **Recepção.** É o primeiro quadro, depois de um voo mínimo de 0,12 s, em que outro jogador fica a no máximo 0,45 altura da bola. Ele precisa ter vindo de longe, e o contato precisa persistir ou a direção da bola precisa mudar.
5. **Duração.** `(quadro_recepcao − quadro_saida) / FPS`. Se a bola ficar perdida por mais tempo do que a interpolação cobre, o resultado é `inconclusivo`, com o motivo registrado.

O replay compensa a panorâmica da câmera ao desenhar a trajetória. A transformação afim entre quadros é estimada com fluxo óptico Lucas-Kanade e RANSAC sobre pontos fora das caixas dos jogadores.

## Profundidade

No YOLO26 Depth, **valores menores indicam superfícies mais próximas da câmera**. A estimativa de cada jogador é a mediana dos pixels válidos dentro da sua máscara. Sem máscara, usa-se a região central da caixa. São estimativas relativas, úteis para comparar jogadores dentro do mesmo quadro, e não medidas em metros.
