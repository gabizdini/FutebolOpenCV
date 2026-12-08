# Relatório — Replay de futebol com OpenCV e Ultralytics YOLO

IFSULDEMINAS Campus Machado · Computação Gráfica · TP2 · Prof. Renan
Integrantes: Gabrieli, Melissa, José Carlos e Laurene

## 1. Trechos escolhidos

| Trecho | Arquivo | Quadros | FPS | Lance |
| --- | --- | --- | --- | --- |
| Ajuste | `08fd33_0.mp4` | 475–540 (66 quadros) | 25 | Passe de primeira de um jogador de verde para um companheiro no círculo central |
| Avaliação | `573e61_0.mp4` | 545–615 (71 quadros) | 25 | Passe entre dois jogadores de branco perto da lateral |

Nenhum dos dois trechos tem corte de câmera. A bola fica visível na saída e na recepção.

## 2. Pipeline

1. **Detecção e rastreamento.** `yolo26n.pt` detecta pessoas (classe 0) em 1280 px. O ByteTrack mantém os IDs com `persist=True`, e o rastreador é reiniciado em cada trecho.
2. **Bola.** Usamos o detector especializado `football-ball-detection.pt` do exemplo Roboflow Sports, rodando numa janela de 640×640 em torno da última posição, com fallback para o quadro inteiro. Entre vários candidatos, a escolha considera a confiança e a distância à posição anterior. Lacunas de até 4 quadros são interpoladas e aparecem como *estimadas*: círculo vazado e linha pontilhada no replay.
3. **Pose.** `yolo26n-pose.pt` roda em recortes ampliados dos até 4 jogadores mais próximos da bola. A pose é associada ao ID pela maior IoU com a caixa rastreada.
4. **Segmentação.** `yolo26n-seg.pt` gera as máscaras, associadas ao passador e ao recebedor por IoU. No replay, elas pintam os dois jogadores (azul para o passador, laranja para o recebedor).
5. **Profundidade.** `yolo26n-depth.pt` roda nos quadros de saída, trajeto e recepção. A estimativa de cada jogador é a mediana da profundidade dentro da sua máscara.
6. **Câmera.** A panorâmica é compensada com fluxo óptico e uma transformação afim estimada com RANSAC, para que a trajetória desenhada acompanhe o campo.

## 3. Lógica de identificação do passe

As distâncias entre bola e pé são divididas pela altura do jogador na imagem. O "pé" é o tornozelo da pose, ou a base da caixa quando a pose não está disponível.

- **Passador e saída.** No quadro anterior, a bola está a no máximo 0,45 altura de um jogador. No quadro atual, passa de 0,45. No seguinte, passa de 0,7 e continua se afastando, com velocidade mínima. O primeiro quadro em que isso acontece é a saída.
- **Gesto (pose).** Medimos o deslocamento de joelho e tornozelo em relação ao quadril entre quadros consecutivos. O pico define o quadro do *chute*. Se ninguém atinge o limiar, a saída é aceita só com bola e rastreamento, e o motivo é registrado.
- **Recebedor e recepção.** É o primeiro jogador diferente do passador, após pelo menos 0,12 s de voo, a chegar a no máximo 0,45 altura da bola. Ele precisa vir de longe e manter o contato no quadro seguinte, ou então a bola precisa mudar de direção.
- **Duração** = (recepção − saída) / 25.
- **Inconclusivo.** Se a bola some por mais de 4 quadros durante a trajetória, a recepção não é verificável e o motivo fica no CSV.

## 4. Ajuste dos parâmetros (trecho `08fd33_0`, Q475–540)

### 4.1 Detecção da bola (item 5.1)

Fonte: `outputs/ajuste/experimento_bola.csv`, 66 quadros.

| Configuração | Quadros com bola | Quadros com vários candidatos | s/quadro (CPU) |
| --- | --- | --- | --- |
| yolo26n genérico (classe *sports ball*), 640 px, conf 0,25 | 42 (64 %) | 0 | 0,27 |
| yolo26n genérico, 1280 px, conf 0,25 | 60 (91 %) | 1 | 0,43 |
| yolo26n genérico, 1280 px, conf 0,05 | 66 (100 %) | 39 | 0,34 |
| Detector Roboflow, 1280 px, conf 0,15 | 63 (95 %) | 7 | 5,45 |

**Efeito observado:**

- **Resolução de entrada.** Passar de 640 para 1280 px foi a mudança que mais ajudou. A bola tem cerca de 13 px no vídeo original e, em 640 px, fica com uns 4 px, pequena demais para o detector. Os quadros com bola subiram de 42 para 60.
- **Limiar de confiança.** Baixar de 0,25 para 0,05 encontrou a bola nos 66 quadros, mas criou candidatos falsos em 39 deles, como placas de publicidade e partes do corpo. Numa varredura do vídeo inteiro, o detector genérico chegou a marcar a placa "SCOUTINGFEED" como bola.
- **Escolha final.** Ficamos com o detector especializado, que achou a bola em 63 quadros com poucos candidatos extras. Os candidatos extras são resolvidos pela regra de continuidade (distância à última posição). Ele é lento na CPU (5,5 s/quadro), então rodamos o detector numa janela de 640×640 em torno da última posição, o que reduziu o tempo da etapa da bola para cerca de 4 minutos no trecho.

### 4.2 Limiares do passe

Na primeira execução, com contato ≤ 0,25 altura e posse mínima de 2 quadros, o resultado foi **inconclusivo**. O lance é um **passe de primeira**: a bola encosta no pé do ID 18 no quadro 483 (distância 0,15) e já se afasta no 484, então a exigência de posse descartava a saída. Removemos a exigência de posse e calibramos contato = 0,45 e afastamento = 0,7. Esses valores também evitam que o ID 20, por onde a bola passa a 0,53 altura no quadro 494, seja tomado como recebedor.

### 4.3 Resultado no ajuste

| Passador | Recebedor | Saída | Chute (pose) | Recepção | Duração |
| --- | --- | --- | --- | --- | --- |
| ID 18 | ID 13 | Q484 | Q485 | Q523 | 1,56 s |

A bola foi detectada em 64 de 66 quadros. As perdas, nos quadros 494 e 495, foram preenchidas por interpolação. A pose confirmou o chute com todos os pontos de quadril, joelho e tornozelo acima de 0,9 de confiança nos três momentos (Q482, Q485, Q488).

## 5. Pose e segmentação

- `figuras/pose_tres_momentos.jpg`: preparação, chute e finalização do passador, com a confiança de cada ponto. Pontos abaixo de 0,3 aparecem com um X vermelho e a anotação "baixa/oculto".
- `figuras/caixa_vs_mascara.jpg`: no ajuste (ID 18, Q485), a caixa tem 3.234 px, dos quais 1.646 pertencem à máscara. **49 % da caixa é fundo**, principalmente gramado entre as pernas abertas no chute e ao redor do tronco. Por isso a máscara é melhor para medir a profundidade do jogador.
- Na avaliação, a figura foi gerada nos quadros da referência manual (`outputs/avaliacao/referencia_manual/figuras/`). A pose representa corretamente o ID 22, com todos os pontos da perna acima de 0,95. A caixa do ID 22 no quadro 563 tem 1.920 px, 776 deles fora da máscara (**40 %**).
- **Dificuldade observada:** a perna do passador da avaliação ocupa só cerca de 30 px de altura. No quadro 563, os dois tornozelos ficam quase sobrepostos e o movimento de joelho e tornozelo entre quadros é pequeno. O chute é um toque curto, não um balanço amplo, e o pico de movimento da perna fica pouco destacado em relação aos quadros vizinhos. Isso enfraquece a pose como evidência do momento do passe em lances de passe curto.

## 6. Profundidade

Ajuste (`outputs/ajuste/profundidade/tabela_profundidade.csv`; menor = mais perto):

| Momento | Quadro | ID 18 (passador) | ID 13 (recebedor) | Mais próximo |
| --- | --- | --- | --- | --- |
| Saída | 484 | 5,47 | 5,83 | 18 |
| Trajeto | 503 | 4,96 | 5,25 | 18 |
| Recepção | 523 | 5,25 | 5,85 | 18 |

A ordem é coerente com a imagem: o passador está mais embaixo no quadro, mais perto da câmera. Limitação: com câmera aberta, cada jogador ocupa cerca de 1.500 a 2.000 pixels, e o mapa é suave. Os jogadores quase não se destacam do gramado, então a mediana tende a refletir a profundidade do campo naquela posição. A variação entre quadros (o passador vai de 5,47 a 4,96) também mostra que a escala do modelo muda de um quadro para outro. Por isso comparamos apenas jogadores dentro do mesmo quadro. Uma avaliação quantitativa exigiria medições de referência da cena.

Avaliação, nos quadros e IDs da referência manual (`outputs/avaliacao/referencia_manual/profundidade/`):

| Momento | Quadro | ID 22 (passador) | ID 7 (recebedor) | Mais próximo |
| --- | --- | --- | --- | --- |
| Saída | 563 | 4,79 | 3,41 | 7 |
| Trajeto | 584 | 4,74 | 3,55 | 7 |
| Recepção | 605 | 4,40 | 3,40 | 7 |

Nos três quadros, o recebedor (ID 7) aparece mais perto da câmera. Isso é coerente com a imagem: ele está bem mais embaixo no campo. **Instabilidade:** o passador quase não se desloca no campo entre a saída e a recepção, mas a estimativa dele cai de 4,79 para 4,40. Nesse intervalo a câmera faz panorâmica, e o modelo reescala o mapa a cada quadro. A máscara do passador também tem só cerca de 1.100 a 1.350 px, o que deixa a mediana mais sensível a pixels de gramado na borda.

## 7. Avaliação (trecho `573e61_0`, Q545–615)

A anotação manual foi feita no `anotar.py` antes de rodar o programa no trecho.

Os cliques da anotação foram associados aos IDs do ByteTrack pela caixa que contém o ponto clicado.

| Medida | Manual | Automático | Diferença (auto − manual) |
| --- | --- | --- | --- |
| Passador | ID 22 | ID 7 | incorreto |
| Recebedor | ID 7 | — | não identificado |
| Saída | Q563 | Q605 | +42 quadros |
| Recepção | Q605 | — | — |
| Duração | 1,68 s | — | — |

**Resultado automático: INCONCLUSIVO**, com os parâmetros congelados do ajuste. O CSV oficial (`outputs/avaliacao/resultado.csv`) mantém esse resultado. Os IDs 22 e 7 ficaram estáveis durante todo o lance, e a bola foi detectada em 63 de 71 quadros.

## 8. Dificuldade observada

O erro da avaliação tem duas causas, visíveis no `outputs/avaliacao/replay.mp4`:

1. **Passe lento × limiar calibrado num passe forte.** No ajuste, a bola se afastava cerca de 0,4 altura de jogador por quadro. Na avaliação, o passe é rasteiro e suave. A distância ao pé do ID 22 vai de 0,14 (Q563) para 0,32, 0,47 e 0,61 (Q566). A regra exige que, no quadro seguinte à saída, a bola já esteja a mais de 0,7 altura. Isso nunca acontece, e a saída verdadeira é descartada. Um critério baseado na tendência de afastamento ao longo de vários quadros, em vez de um limiar fixo no quadro seguinte, resolveria esse caso.
2. **Falso positivo da bola logo após a recepção.** A bola não foi detectada em Q605–608 e Q610–613, e no Q609 o detector marcou um objeto a mais de 300 px da trajetória. Como as duas lacunas têm 4 quadros, a interpolação ligou a bola verdadeira (Q604) ao falso positivo (Q609). Isso criou uma trajetória artificial saindo do pé do ID 7, que o sistema tomou como uma nova "saída" no Q605. Descartar candidatos com salto de posição incompatível com a velocidade recente teria evitado o erro.

Por causa disso, as evidências de pose, segmentação e profundidade da avaliação foram geradas **com os quadros e IDs da referência manual**, com o comando `python main.py evidencias-referencia --clipe avaliacao`. Elas ficam em `outputs/avaliacao/referencia_manual/`, e o replay correspondente indica no título que os eventos vêm da referência manual.

No ajuste, as dificuldades principais foram:

1. A distinção entre passe de primeira e condução, resolvida com o ajuste dos limiares.
2. A panorâmica da câmera, que deslocava a trajetória desenhada até a compensação por fluxo óptico.

## 9. Uso de IA

O assistente Claude (Anthropic) ajudou na implementação do código e na redação deste relatório. O grupo é responsável pela escolha dos trechos, pela anotação manual, pela revisão dos resultados e pela apresentação.
