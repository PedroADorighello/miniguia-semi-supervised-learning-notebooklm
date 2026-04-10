# Miniguia de Estudos: Aprendizagem Semi-Supervisionada em Vídeos
**Desafio de Projeto DIO:** Criando um Especialista com NotebookLM

---

## Contexto e Objetivos
A compreensão de vídeo por modelos de Deep Learning esbarra em um grande desafio de generalização: o custo proibitivo e a lentidão da anotação humana. Este caderno temático explora como a **Aprendizagem Semi-supervisionada (SSL)** resolve essa escassez de dados, otimizando a generalização dos modelos em cenários do mundo real.

**Objetivos de Estudo:**
* Compreender as diferenças arquiteturais entre paradigmas de aprendizado no domínio de vídeo.
* Mapear técnicas de estado-da-arte.
* Estruturar um referencial teórico sólido para pesquisas de Iniciação Científica na área de IA.

---

## Fontes
Para alimentar o NotebookLM, foram selecionados artigos científicos e documentações técnicas com foco em visão computacional:

1. **<a id="ref-1"></a> [[Vídeo] What is Semi-Supervised Learning? (IBM Technology):](https://www.youtube.com/watch?v=C3Lr6Waw66g)** Utilizado para fundamentar a base de conhecimento da IA com conceitos introdutórios (como Pseudo-rótulos e Active Learning).
2. **<a id="ref-2"></a> [[Artigo] AI Atlas: Degrees of Supervision (Glasswing VC):](https://glasswing.vc/blog/ai-atlas-10-degrees-of-supervision/)** Escolhido para dar à IA uma visão macro do mercado, permitindo que ela compare a aprendizagem Semi-supervisionada com outras abordagens do ecossistema de Machine Learning.
3. **<a id="ref-3"></a> [[Paper] CapsuleVOS - Video Object Segmentation (ICCV 2019):](https://arxiv.org/pdf/1910.00132)** Artigo inserido para contextualizar a IA sobre os desafios arquiteturais clássicos da visão computacional em vídeos, como a consistência temporal e a oclusão de objetos.
4. **<a id="ref-4"></a> [[Paper] Boosting Semi-supervised Video Action Detection with Temporal Context (WACV 2025):](https://openaccess.thecvf.com/content/WACV2025/papers/Kwon_Boosting_Semi-Supervised_Video_Action_Detection_with_Temporal_Context_WACV_2025_paper.pdf)** Material de estado da arte. Serve para forçar os limites da IA na extração de técnicas modernas de modelagem temporal em cenários de extrema escassez de dados.

---

## Engenharia de Prompts e "Cicatrizes" (troubleshooting)
O maior desafio foi forçar a IA a sair de explicações genéricas e aprofundar-se nas complexidades da dimensionalidade dos vídeos. Abaixo está a evolução da engenharia de prompt:

| Versão | Prompt Utilizado | Resultado Obtido | A "Cicatriz" (Problema) | Solução Aplicada | Fontes Consultadas |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **V1 (Zero-Shot)** | *"Quais as diferenças entre aprendizagem supervisionada, não supervisionada e semi-supervisionada?"* | Definição genérica e rasa. | Faltou profundidade técnica e não relacionou com os papers. | Adicionar contexto do domínio de visão computacional. | <a href="#ref-1">[1]</a>, <a href="#ref-2">[2]</a> |
| **V2 (Contexto)** | *"Melhore a explicação anterior. Foque exclusivamente em como a aprendizagem semi-supervisionada é aplicada em tarefas de Deep Learning para compreensão de vídeo, utilizando os exemplos citados nos documentos fornecidos."* | Resposta focada, mas estruturada em texto corrido muito denso. | Dificuldade de leitura e comparação direta dos métodos. | Exigir formatação específica e definir uma "Persona" especialista. | <a href="#ref-1">[3]</a>, <a href="#ref-2">[4]</a>|
| **V3 (Persona + Estrutura)** | *"Aja como um pesquisador sênior de Deep Learning. Compare os paradigmas de aprendizagem supervisionada, não supervisionada e semi-supervisionada, focando no problema de generalização em modelos de vídeo. Para a aprendizagem semi-supervisionada, extraia dos artigos fornecidos um exemplo prático da arquitetura ou técnica utilizada (como pseudo-rótulos ou aprendizado contrastivo) para lidar com a falta de anotações humanas. Formate a resposta em uma tabela comparativa."* | **Sucesso.** Tabela comparativa densa, citando técnicas como Pseudo-labeling e TCL. | N/A (Prompt Final validado) | N/A | <a href="#ref-1">[1]</a>, <a href="#ref-2">[2]</a>, <a href="#ref-1">[3]</a>, <a href="#ref-2">[4]</a>|

<details>
<summary><b>Saída do prompt V1</b></summary>
A principal diferença entre essas abordagens reside no grau de intervenção humana exigido e na proporção de dados rotulados e não rotulados utilizados durante a fase de treinamento de um modelo de Inteligência Artificial

**Aprendizagem Supervisionada** Nesta abordagem, o modelo é treinado usando um conjunto de dados totalmente rotulado, ou seja, dados que possuem resultados ou categorias conhecidas. O objetivo principal é descobrir como os dados de entrada se conectam a essas saídas já definidas.

* **Vantagens:** Oferece alta precisão preditiva e proporciona interpretabilidade e transparência, já que é mais fácil entender como as mudanças nos dados de entrada afetam os resultados.

* **Desvantagens:** O processo de rotulagem (criar a base de verdade para o modelo) é manual, sendo frequentemente tedioso, demorado e, em casos específicos, exigindo especialistas no domínio.

* **Casos de Uso:** Funciona melhor quando há tarefas de previsão bem definidas, como classificação de imagens, análise de sentimentos e detecção de fraudes.

**Aprendizagem Não Supervisionada** O modelo é treinado usando apenas dados brutos e não rotulados, sem resultados pré-definidos. O algoritmo tem como objetivo descobrir padrões ocultos, estruturas ou relacionamentos por conta própria.

* **Vantagens:** É uma alternativa mais econômica, pois elimina o custo e o tempo da rotulagem de dados. Além disso, oferece grande flexibilidade, podendo ser usado para descobrir insights inesperados em diversos domínios de problemas.

* **Casos de Uso:** Ideal para agrupar clientes por comportamento de compra (clustering), análise de séries temporais, detecção de anomalias e redução de dimensionalidade.

**Aprendizagem Semi-supervisionada** Esta é uma abordagem híbrida que combina uma pequena quantidade de dados rotulados com uma grande quantidade de dados não rotulados. Os dados rotulados orientam o processo de aprendizagem, enquanto os dados não rotulados ajudam o algoritmo a compreender a estrutura subjacente das informações de forma mais ampla.

* **Vantagens:** Melhora o desempenho e a capacidade de generalização do modelo, ajudando a evitar o problema do sobreajuste *(overfitting)* que ocorre quando um modelo memoriza um conjunto pequeno de dados rotulados e falha ao classificar novas informações. Além de ter um custo menor que a aprendizagem supervisionada, é excelente para lidar com cenários onde os dados rotulados iniciais são incompletos ou enviesados.

* **Técnicas comuns:** Utiliza métodos como a atribuição de pseudo-rótulos (onde o modelo prevê rótulos com base em probabilidades para os dados desconhecidos), agrupamento por similaridade, pré-processamento com auto-codificadores para extrair características visuais essenciais e aprendizado ativo, que aciona humanos para rotular apenas as amostras em que o algoritmo teve baixa confiança.

* **Casos de Uso:** Classificação de texto, reconhecimento de fala, detecção de objetos e sequenciamento genético.
</details>

<details>
<summary><b>Saída do prompt V2</b></summary>
Na compreensão de vídeo utilizando Deep Learning, a aprendizagem semi-supervisionada ganha uma camada adicional de complexidade: além da dimensão espacial (a imagem em si), os algoritmos precisam integrar o contexto temporal (a evolução das informações ao longo do tempo). Os documentos fornecidos ilustram a aplicação dessa abordagem em duas tarefas específicas de análise de vídeo:

1. **Detecção de Ação em Vídeo (Video Action Detection)** O objetivo desta tarefa é localizar os atores no espaço-tempo e classificar suas ações simultaneamente, utilizando um pequeno subconjunto de vídeos com anotações manuais e uma vasta quantidade de vídeos não rotulados. A aprendizagem semi-supervisionada é aplicada utilizando as seguintes inovações:
   
    * **Aumento de visão cruzada temporal (Temporal cross-view augmentation):** O modelo amostra dois clipes do mesmo vídeo não rotulado que possuem carimbos de tempo diferentes, mas que compartilham um subconjunto de quadros. O algoritmo então aplica a regularização de consistência aos quadros compartilhados e a aprendizagem contrastiva aos quadros não compartilhados. Isso força o modelo a gerar representações de recursos consistentes, tornando-o robusto às variações temporais e de aparência da mesma ação.


    * **Fusão de contexto global-local:** Baseia-se no princípio de que quadros diferentes contêm informações espaço-temporais que se complementam. O modelo extrai características latentes de quadros distintos dentro de um clipe, combina-as para formar uma "perspectiva global" do contexto e funde essa informação global com as características locais de cada quadro individual.

   * **Arquitetura Professor-Aluno (Mean Teacher):** Emprega duas redes, onde a rede "professora" gera pseudo-supervisões para guiar a rede "aluna", garantindo que as previsões de ação sejam consistentes tanto quadro a quadro (no domínio espacial) quanto através de diferentes recortes de tempo (no domínio temporal).

2. **Segmentação de Objetos em Vídeo (Video Object Segmentation)** Nesta área, o desafio da aprendizagem semi-supervisionada consiste em segmentar um objeto ao longo de todo o vídeo recebendo a máscara de segmentação de apenas um quadro de referência inicial. Uma solução de Deep Learning exemplar é a rede baseada em cápsulas (CapsuleVOS), que aplica os seguintes mecanismos:

   * **Redes de Cápsulas e Roteamento por Atenção:** O modelo gera "cápsulas de quadro" (que aprendem a modelar o objeto de interesse do primeiro quadro rotulado) e "cápsulas de vídeo" (que modelam vários quadros não rotulados ao mesmo tempo). Através de um algoritmo de roteamento baseado em atenção, o modelo condiciona as cápsulas de vídeo, encontrando similaridades e filtrando o que não corresponde ao objeto do quadro inicial, permitindo segmentar múltiplos quadros simultaneamente sem depender de cálculos complexos de fluxo óptico.

   * **Módulos de Memória Recorrente (ConvLSTM):** Redes recorrentes são utilizadas para manter as informações sobre a evolução temporal do objeto. Isso é vital para que a rede "se lembre" do objeto que precisa rastrear em situações complexas, como quando o objeto sofre oclusão severa ou sai e entra novamente na cena.

   * **Módulo de Zoom Parametrizado:** Para evitar a perda de resolução ao processar vídeos, o modelo aprende a isolar caixas delimitadoras e dar "zoom" em regiões espaciais específicas relevantes, o que é crucial para identificar e manter a consistência da segmentação de objetos muito pequenos que se movem rapidamente.

</details>

<details>
<summary><b>Saída do prompt V3</b></summary>

Como um pesquisador sênior de Deep Learning, é essencial compreender que o processamento de vídeos impõe desafios de alta dimensionalidade espaço-temporal. A forma como escolhemos supervisionar o treinamento afeta diretamente a capacidade de generalização do modelo — ou seja, sua aptidão para performar bem em cenários e dados do mundo real que não foram vistos durante o treinamento.

Abaixo, apresento a comparação dos três paradigmas aplicados à compreensão de vídeo, com destaque para a resolução do problema de generalização e exemplos arquiteturais.

| **Paradigma** | **Abordagem de Dados** | **O Problema da Generalização em Vídeo** | **Exemplo Prático e Arquitetura** |
| :--- | :--- | :--- | :--- |
| **Aprendizagem Supervisionada** | O modelo é treinado usando um conjunto de dados onde todas as saídas são conhecidas e rotuladas. O objetivo é mapear a entrada para a categoria correta com alta precisão preditiva. | **Alto risco de overfitting (sobreajuste) e memorização de vieses.** A anotação manual de vídeos quadro a quadro é proibitivamente cara e demorada. Consequentemente, os conjuntos de dados tendem a ser pequenos e com pouca diversidade. O modelo pode decorar cenários específicos (ex: associar ações ao fundo da imagem, ou classificar cães apenas por estarem em ambientes externos) em vez de aprender as características robustas reais da ação ou objeto, falhando ao generalizar para novos vídeos. | Treinamento direto combinando perdas clássicas de classificação (spread loss) e de localização espaço-temporal (cross-entropy e dice loss) utilizando o *ground truth* estabelecido por humanos. |
| **Aprendizagem Não Supervisionada** | O modelo é treinado usando apenas dados brutos não rotulados para descobrir padrões estruturais ou relacionamentos ocultos de forma autônoma. | **Ausência de direcionamento semântico.** Embora evite o viés introduzido por anotadores humanos e ofereça grande flexibilidade para encontrar estruturas intrínsecas nos dados, a falta de um "alvo" dificulta que o algoritmo generalize para tarefas semânticas precisas e complexas (como localizar uma ação exata no espaço-tempo) sem supervisão adicional. | Utilização de Auto-codificadores (Autoencoders) no pré-processamento para extrair representações essenciais (formas, texturas, características de movimento), ou algoritmos de Clustering para agrupar comportamentos baseando-se no pressuposto de que quadros similares pertencem à mesma classe. |
| **Aprendizagem Semi-supervisionada** | Abordagem híbrida que utiliza uma pequena quantidade de dados rotulados para guiar o aprendizado, juntamente com uma grande quantidade de dados não rotulados. | **Solução efetiva para generalização em larga escala.** Ao incorporar vídeos não rotulados, expandimos maciçamente o espaço de características do modelo. Isso dá ao algoritmo muito mais contexto para aprender invariâncias visuais e temporais, tornando-o capaz de lidar com uma população de dados mais diversa e representativa, mitigando o overfitting e melhorando drasticamente o desempenho em dados inéditos. | **Arquitetura Mean Teacher com Aumento de Visão Cruzada Temporal e Aprendizado Contrastivo:**<br><br>Para lidar com a falta de rótulos, empregam-se duas redes: o "Professor" (Teacher) e o "Aluno" (Student). O modelo gera pseudo-rótulos (previsões probabilísticas) para guiar o aprendizado.<br><br>Na prática, extraem-se dois clipes não rotulados do mesmo vídeo com carimbos de tempo diferentes, mas que compartilham alguns quadros. O algoritmo aplica uma perda de consistência (garantindo que o modelo produza embeddings idênticos para os quadros compartilhados, seja pelo Professor ou Aluno) e aprendizado contrastivo nos quadros não compartilhados (aproximando representações de atores e afastando o fundo do vídeo). Isso força a rede a construir representações que resistem a variações de tempo e aparência, resultando em uma generalização superior. |

**Notas Adicionais sobre Implementação Prática:** Além do aprendizado contrastivo temporal, em tarefas como a de Segmentação de Objetos em Vídeo, a falta de anotações humanas pode ser superada substituindo o fluxo óptico computacionalmente pesado por Redes de Cápsulas (CapsuleVOS). O modelo utiliza um algoritmo de roteamento baseado em atenção que condiciona o vídeo não rotulado recebendo apenas o pseudo-rótulo ou a máscara do primeiro quadro. Ao filtrar o que não é similar ao quadro inicial, o modelo propaga a segmentação por todo o vídeo não rotulado aprendendo a generalizar sobre oclusões e objetos pequenos sem depender de rotulagem densa.

</details>

---

## Miniguia de Estudo Consolidado

### 1. Resumo Estruturado: O Desafio da Generalização
A transição de imagens estáticas para o domínio de vídeo impõe desafios únicos devido à densidade massiva de dados e redundância temporal. A Aprendizagem Semi-supervisionada surge como solução para evitar o *overfitting* em dados limitados, mitigando o ruído através de técnicas que exploram o fluxo do movimento e consistências temporais.

| **Paradigma** | **Abordagem de Dados** | **O Problema da Generalização em Vídeo** | **Exemplo Prático e Arquitetura** |
| :--- | :--- | :--- | :--- |
| **Aprendizagem Supervisionada** | O modelo é treinado usando um conjunto de dados onde todas as saídas são conhecidas e rotuladas. O objetivo é mapear a entrada para a categoria correta com alta precisão preditiva. | **Alto risco de overfitting (sobreajuste) e memorização de vieses.** A anotação manual de vídeos quadro a quadro é proibitivamente cara e demorada. Consequentemente, os conjuntos de dados tendem a ser pequenos e com pouca diversidade. O modelo pode decorar cenários específicos (ex: associar ações ao fundo da imagem, ou classificar cães apenas por estarem em ambientes externos) em vez de aprender as características robustas reais da ação ou objeto, falhando ao generalizar para novos vídeos. | Treinamento direto combinando perdas clássicas de classificação (spread loss) e de localização espaço-temporal (cross-entropy e dice loss) utilizando o *ground truth* estabelecido por humanos. |
| **Aprendizagem Não Supervisionada** | O modelo é treinado usando apenas dados brutos não rotulados para descobrir padrões estruturais ou relacionamentos ocultos de forma autônoma. | **Ausência de direcionamento semântico.** Embora evite o viés introduzido por anotadores humanos e ofereça grande flexibilidade para encontrar estruturas intrínsecas nos dados, a falta de um "alvo" dificulta que o algoritmo generalize para tarefas semânticas precisas e complexas (como localizar uma ação exata no espaço-tempo) sem supervisão adicional. | Utilização de Auto-codificadores (Autoencoders) no pré-processamento para extrair representações essenciais (formas, texturas, características de movimento), ou algoritmos de Clustering para agrupar comportamentos baseando-se no pressuposto de que quadros similares pertencem à mesma classe. |
| **Aprendizagem Semi-supervisionada** | Abordagem híbrida que utiliza uma pequena quantidade de dados rotulados para guiar o aprendizado, juntamente com uma grande quantidade de dados não rotulados. | **Solução efetiva para generalização em larga escala.** Ao incorporar vídeos não rotulados, expandimos maciçamente o espaço de características do modelo. Isso dá ao algoritmo muito mais contexto para aprender invariâncias visuais e temporais, tornando-o capaz de lidar com uma população de dados mais diversa e representativa, mitigando o overfitting e melhorando drasticamente o desempenho em dados inéditos. | **Arquitetura Mean Teacher com Aumento de Visão Cruzada Temporal e Aprendizado Contrastivo:**<br><br>Para lidar com a falta de rótulos, empregam-se duas redes: o "Professor" (Teacher) e o "Aluno" (Student). O modelo gera pseudo-rótulos (previsões probabilísticas) para guiar o aprendizado.<br><br>Na prática, extraem-se dois clipes não rotulados do mesmo vídeo com carimbos de tempo diferentes, mas que compartilham alguns quadros. O algoritmo aplica uma perda de consistência (garantindo que o modelo produza embeddings idênticos para os quadros compartilhados, seja pelo Professor ou Aluno) e aprendizado contrastivo nos quadros não compartilhados (aproximando representações de atores e afastando o fundo do vídeo). Isso força a rede a construir representações que resistem a variações de tempo e aparência, resultando em uma generalização superior. |

### 2. Glossário Técnico
* **Aprendizagem Semi-supervisionada (SSL):** Paradigma de treinamento que combina uma pequena quantidade de dados rotulados (ground truth) com vastos conjuntos de dados não rotulados. O objetivo é expandir o contexto do modelo e melhorar a generalização sem o custo proibitivo da anotação humana massiva.
* **Pseudo-rótulos (Pseudo-labeling / Wrapper Method):** Previsões (frequentemente probabilísticas) geradas por um modelo treinado para dados não rotulados. Quando o modelo possui alta confiança nessas previsões, elas são tratadas como "verdades absolutas" para retreinar e aprimorar a rede iterativamente.
* **Overfitting Espaço-Temporal:** Falha de generalização onde o modelo memoriza vieses específicos dos dados de treino (ex: associar a ação de "nadar" apenas a pixels azuis do fundo, ou depender de um ritmo de quadros específico), falhando ao analisar o mesmo evento em cenários ou velocidades diferentes.
* **Arquitetura Mean Teacher (Professor-Aluno):** Estrutura de rede dupla usada no estado da arte do SSL. Uma rede "Professora" (cujos pesos são atualizados lentamente de forma exponencial) gera pseudo-supervisão estável e de alta qualidade para guiar os gradientes de uma rede "Aluna", evitando o viés de confirmação rápido.
* **Aumento de Visão Cruzada Temporal (Temporal Cross-View Augmentation):** Técnica que extrai diferentes recortes de tempo de um mesmo vídeo (que compartilham quadros intermediários). Ela aplica uma perda matemática para forçar o modelo a gerar representações idênticas para os quadros compartilhados, independentemente do contexto inicial ou final do recorte.
* **Fusão de Contexto Global-Local:** Mecanismo que extrai um "resumo semântico" de um quadro inteiro (separando o ator do fundo) e funde essa informação global com as características locais do quadro seguinte, propagando o entendimento da cena como um "efeito dominó" temporal ao longo do vídeo.

### 3. Prompts Reutilizáveis
Se você quiser explorar esse mesmo nível de profundidade em outros temas, utilize este template:

> **Template de Especialista (Persona + Tabela):**
> *"Aja como um [INSERIR PROFISSÃO/ESPECIALISTA]. Compare as abordagens [A, B e C], focando especificamente no problema de [INSERIR DESAFIO TÉCNICO DO SEU TEMA]. Extraia dos documentos fornecidos um exemplo prático de [TÉCNICA OU FERRAMENTA] utilizada para resolver esse problema. Formate a resposta final em uma tabela comparativa contendo: Paradigma, Desafio e Exemplo Prático."*

> **Template de Conflito Cognitivo (Cruzar Fontes):**
> *"Aja como um professor universitário. Use a base conceitual da fonte [INSERIR FONTE BÁSICA/DIDÁTICA] para explicar a técnica avançada proposta na fonte [INSERIR FONTE COMPLEXA/PAPER]. Simplifique a matemática/lógica complexa usando a didática da primeira fonte."*

> **Template de Análise de Lacunas (Gap Analysis):**
> *"Analisando as fontes que eu forneci sobre [TEMA DO ESTUDO], quais conceitos fundamentais, arquiteturas ou métricas de avaliação estão ausentes ou explicados de forma muito superficial? Gere uma lista de [NÚMERO] termos de busca otimizados para que eu possa procurar novos artigos complementares."*

---
Desenvolvido por **Pedro Andrade Dorighello** para o Bootcamp da DIO.