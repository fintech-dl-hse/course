# Материалы курса Глубинное обучение

* Прогон курса в [2026 году](https://github.com/fintech-dl-hse/course/tree/2026)
* Прогон курса в [2025 году](https://github.com/fintech-dl-hse/course/tree/2025)
* Прогон курса в [2024 году](https://github.com/fintech-dl-hse/course/tree/2024)
* Прогон курса в [2023 году](https://github.com/fintech-dl-hse/course/tree/2023)
* Прогон курса в [2022 году](https://github.com/fintech-dl-hse/course/tree/2022)
* [Разборы семинаров 2022 года](https://youtube.com/playlist?list=PLCNrwCOlxMPxUnJNtthxVdL3eYAj0Lp1Q)

### Планируется

* ~15 лекций и семинаров
* ~12 домашек + 3 бонусных домашки

Материалы будут выкладываться в течение курса.

**Обратная связь.** пожалуйста, заполняйте формы обратной связи. Желательно заполнять открытые вопросы --- в них можете высказать все, что угодно)

**Сложность курса.** Понятно, что на курсе есть люди с разными бэкграундами. Если вам что-то не понятно, не стесняйтесь задавать вопрос.

## Как задавать вопросы?

* не стесняться, не бывает глупых вопросов
* в общий чатик --- так есть вероятность, что вам может помочь кто-то из одногруппников быстрее, чем преподаватель и на преподавателей меньше нагрузка
* на лекциях или семинарах
* в личку


## Как построены семинары?

* Работа над ошибками по обратной связи. Если че-то не нравится на семах, пишите в формочки обратной связи, будем думать
* Повторение, что прошли на прошлом семе
* Новый материал
* Блиц по новому материалу
* Обзор домашки, если она есть

## Квизы

После занятия в [боте](https://t.me/fintech_dl_hse_bot) будет открываться квиз с открытыми вопросами по темам занятия.
Квиз — допуск к работе над домашкой: пока квиз по теме занятия не решён, инвайт на соответствующую домашку не выдаётся.
Отдельных баллов за квизы нет.

Сроки закрытия квизов на 2027 год объявим отдельно.


## Домашки

| Домашка                  | Количество баллов |
| ------------------------ | ----------------- |
| mlp                      | 1                 |
| weight-init              | 1                 |
| activations              | 1                 |
| optimization             | 2                 |
| batchnorm                | 1                 |
| dropout                  | 1                 |
| pytorch-basics           | 2                 |
| vae                      | 2                 |
| diffusion                | 2                 |
| tokenization             | 2                 |
| rnn-attention            | 2                 |
| transformer-attention    | 2                 |
| efficiency               | 1                 |
| llm-agent                | 2                 |


Максимум можно получить 22 балла за все домашки.

**Штрафы:** За просрочку за каждый день будет сниматься по `10%` от оценки, но суммарно штраф не может быть более `30%`. Жестких дедлайнов нет. Если сдаешь через 3 дня домашку, штраф `30%`. Если сдаешь через месяц, штраф тоже `30%`

**Списывание (!):** За списывание зануляются все работы. Если используете код из открытых источников, пожалуйста указывайте ссылки.

**Сдача:** Домашки будут сдаваться в GitLab ФКН.

В домашках настроено автоматическое оценивание. Временем сдачи домашки будет считаться
время, когда прошли пайплайны (то есть не время коммита, а время пуша + время на прогон тестов).
За попытки хакнуть, поломать или обмануть автогрейдер балл за домашку зануляется.

За неоптимальные решения или за неправильные решения баллы могут снижаться.

**Защита:** Только по результатам автогрейдера за домашку можно получить не более половины её максимального балла. Чтобы претендовать на большую оценку, нужно защитить домашку ассистенту. Ассистенты и порядок записи на защиту будут в закрепе чата курса.

## 🎁 Бонусные домашки

| Домашка                  | Количество баллов |
| ------------------------ | ----------------- |
| 🎁 autograd-mlp             | 1                 |
| 🎁 muon                     | 2                 |
| 🎁 letters                  | 4                 |
| 🎁 multimodal-llm           | 4                 |
| 🎁 clip                     | 1                 |

* Бонусными домашками можно закрыть какие-то домашки, которые вам не хочется делать или покрыть штрафы за дедлайны.
* Больше 8 баллов за домашки даже с учетом бонусных баллов получить нельзя.
* Бонусными домашками нельзя закрыть баллы за экзамен.

## Формула

Итоговая формула - взвешенная сумма оценки за домашки и за экзамен.

$$ O_{hse} = 0.8 \cdot O_{hw} + 0.1 \cdot O_{exam3} + 0.1 \cdot O_{exam4} $$

$ O_{exam3} $ и $ O_{exam4} $ - оценки за экзамен соответственно 3 и 4 модуля

### Экзамен

**Допуск:** Допуск к экзамену не связан с квизами: квизы служат только допуском к домашкам.

**Список вопросов к экзамену** TODO


## Примерный план занятий на 2027 год

План для 1-го курса магистратуры «Финансовые технологии и анализ данных». Первое занятие планируем на **понедельник, 11 января**. Даты и время конкретной группы сверяйте с [расписанием программы](https://www.hse.ru/ma/fintech/timetable1).

Третий модуль длится с 9 января по 24 марта, четвёртый — с 1 апреля по 20 июня.

Сессии ВШЭ проходят 25–31 марта и 21–30 июня. В таблице «—» обозначает пропуск по решению преподавателя, «?» — пока свободную дату.

| Дата | Лекция | Домашка |
|---|---|---|
| 11.01 | Введение в глубинное обучение. Обучение нейросетей. Алгоритм обратного распространения ошибки. [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) | mlp, 🎁 autograd-mlp |
| 18.01 | Функции активации. Задачи и функции потерь. Инициализация весов. Lottery Ticket Hypothesis | weight-init, activations |
| 25.01 | Оптимизация. SGD, Adam, Muon. Регуляризация: dropout, weight decay | dropout, optimization, 🎁 muon |
| 01.02 | Сверточные сети. | pytorch-basics, batchnorm |
| 08.02 | Задачи Computer Vision. | 🎁 letters |
| 15.02 | Генеративные модели: GAN. |  |
| 22.02 | Генеративные модели: AE, VAE. | vae |
| 01.03 | Генеративные модели: Diffusion. | diffusion |
| 08.03 | 📅 выходной |  |
| 15.03 | — |  |
| 22.03 | ? |  |
| 29.03 | 🎓 Экзамен за 3-й модуль |  |
| 05.04 | — |  |
| 12.04 | NLP, Word2vec. Tokenization: BPE, WordPiece | tokenization |
| 19.04 | Рекуррентные сети. Attention. | rnn-attention |
| 26.04 | Encoder-only, Decoder-only, Encoder-Decoder Transformers. Positional Encoding: Sinusoidal PE, RoPE. | transformer-attention |
| 03.05 | 🌿 каникулы |  |
| 10.05 | 📅 выходной |  |
| 17.05 | Pretrained transformers in NLP. Self-Supervised Learning. Large Language Models. Scaling Laws. In context learning. (Seminar: + Distributed Train, Evaluation) |  |
| 24.05 | Evaluation. Sampling strategies. Test time scaling: COT. RAG | efficiency |
| 31.05 | Function Calling. MCP. Agent = LLM + Harness. Guardrails. AI Tokenomics. Agentic patterns. Agentic RAG. | llm-agent (+mcp) |
| 07.06 | Vision Transformers. Self-supervised, contrastive learning. | clip, 🎁 multimodal-llm |
| 14.06 | ? |  |
| 21.06 | 🎓 Экзамен за 4-й модуль |  |
| 28.06 | 📝 сессия |  |

[График магистратуры, набор 2026 года (PDF)](https://www.hse.ru/dbs/education/sp_Schedule_27678.pdf) · [Типовой график ВШЭ с уточнёнными праздниками (PDF)](https://www.hse.ru/pubs/share/direct/1205380356.pdf)

<!--
**Дополнительные темы:**
* Мультимодальные модели (🎁 multimodal-llm)
* Эволюционные алгоритмы и LLM - AlphaEvolve
* Методы интерпретируемости глубоких нейросетевых моделей - SAE, Activation Patching
* Устройство GPU. Низкоуровневое программирование на Triton
* Эффективность LLM (квантизация, спекулятивный декодинг, дистилляция, прунинг)
* GNN - графовые нейросети
-->


## Литература

* *Глубокое обучение. Погружение в мир нейронных сетей.* С. Николенко, А. Кадурин, Е. Архангельская.

* *Глубокое обучение.* Я. Гудфеллоу, Й. Бенджио, А. Курвилль.
Есть английская версия: [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/).

* *Understanding deep learning.* S. Prince.
[https://udlbook.github.io/udlbook/](https://udlbook.github.io/udlbook/).

* *Dive into Deep Learning.* A. Zhang, Z. Lipton, M. Li, A.
Smola.
[https://d2l.ai/](https://d2l.ai/).


## Полезные материалы

* [Материалы с курса бакалавриата](https://github.com/aosokin/dl_cshse_ami/tree/master/2021-fall)
* [Курс ШАДа](https://github.com/yandexdataschool/Practical_DL)
* [Курс Стендфорда про CV with DL](https://cs231n.github.io/)
* [Курс Стендфорда про NLP with DL](http://web.stanford.edu/class/cs224n/) --- один из лучших курсов про NLP
* [DLSchool](https://www.dlschool.org/) --- много классных домашек и проект в конце курса, там есть и про NLP, и про CV, на некоторых прогонах затрагивали и работу со звуком (на ютубе можно найти записи прогонов прошлых лет, на степики старые прогоны курса тоже можно найти)
* [Вводный курс Семена Козлова](http://dlcourse.ai/)
* [Lena Voita](https://lena-voita.github.io) --- классный блог и курс по NLP
* [Jay Alammar](https://jalammar.github.io/), [Sebastian Ruder](https://ruder.io/) --- еще популярные блоги про NLP
* [distill.pub](https://distill.pub/) --- журнал с красивыми визуализациями
* [paperswithcode](https://paperswithcode.com/) --- сравнение разных архетектур/задач
* [How To Read Papers](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf)
* [Annotated deep learning paper implementations](https://github.com/labmlai/annotated_deep_learning_paper_implementations)

## Годные телеграм-каналы

* [Сиолошная](https://t.me/seeallochnaya) - канал Игоря Котенкова, у него и [youtube-канал годный](https://www.youtube.com/@stalkermustang/featured)
* [gonzo-обзоры ML статей](https://t.me/gonzo_ML) - текстовые разборы статей
* [AIRI Community](https://t.me/c/2345326588/1) - AIRI
* [GigaDev — разработка GigaChat](https://t.me/gigadev_channel) - Команда разработки GigaChat
* [Yandex for ML](https://t.me/yandexforml) - обратите внимание [на закрепленный пост](https://t.me/yandexforml/195)


## Что еще?

**Гуглите и общайтесь с GPT:** эти и многие другие материалы легко находятся, если вы пытаетесь разобраться в какой-то теме.

**Читайте документацию:** в [Pytorch Docs](https://pytorch.org/docs/stable/index.html), [Pytorch Tutorials](https://pytorch.org/tutorials/) можно найти и описание методов, и формулы, и ссылки на статьи.

**Читайте статьи:** большинство концептов, которые мы проходим в этом курсе, были опубликованы в статьях, которые доступны на [arxiv](https://arxiv.org/). Где следить за самыми современными методами: конференции NeurIPS, ICML, ICLR, CVPR, ACL, блоги крупных компаний [Google AI](https://ai.googleblog.com/), [DeepMind](https://deepmind.com/blog), [OpenAI](https://openai.com/blog/), [Meta AI](https://ai.facebook.com/blog/).
