# YeNet: подготовка датасета через GNU Octave (v3)

Цель — повторить экспериментальный протокол Ye et al., 2017, DOI 10.1109/TIFS.2017.2710946, используя предоставленные оригинальные MATLAB-архивы DDE Lab WOW и S-UNIWARD и текст HILL с указанием авторства Ming Wang (2014), присланный пользователем. HILL.m в архиве — транскрипция этого текста с нормализованными пробелами. Сами функции стоимости и формулы вероятностей не переписаны. Octave — не MATLAB: побитовое совпадение с экспериментом 2017 года не заявляется.

## Установка

Распакуйте архив в отдельную папку `yenet_octave_v3` внутри проекта, перейдите в неё. В активном conda-окружении:

```bash
python -m pip install numpy Pillow
python -m unittest -v test_pipeline test_octave_backend
python prepare_reference_matlab.py --mode checked --out reference_octave_checked
python smoke_octave.py --cover ../datasets/BOSSbase_1.01_bmp_256x256_cover_images/5343.bmp
```

GNU Octave 8.4.0 и image 2.14.0 уже установлены у пользователя. При отсутствии пакета в Debian/Ubuntu: `sudo apt install octave octave-image`. MATLAB, matlabengine, oct2py и conseal не нужны. Архив содержит предоставленные ZIP DDE Lab и HILL.m, отдельное скачивание не требуется. Python-тесты используют тестовый процесс, а `smoke_octave.py` запускает настоящий Octave. Последний должен вывести `REAL OCTAVE SMOKE TEST PASSED`.

## Режимы

* `checked` (рекомендован для основного устойчивого эксперимента): оригинальные карты стоимости, формулы вероятностей и случайное тернарное встраивание; внутренний RNG заменён на управляемый `rng(seed,'twister')`; невозможные переходы на 0/255 имеют бесконечную стоимость, верхний поиск ограничен 60 итерациями, бинарный — 300, а фактическая расчётная энтропия проверяется до выборки. Это документированный численный вариант, а не неизменённый исходник.
* `strict`: те же исходные численные ограничения и конечные wetCost, что в предоставленных кодах, с управляемым RNG и проверкой энтропии. Возможна остановка на проблемном изображении; ни пропуска, ни автоматического переключения режима нет. Для отдельного эксперимента: `python prepare_reference_matlab.py --mode strict --out reference_octave_strict`; затем во всех командах `--reference-dir reference_octave_strict` и новые выходные папки.

Рабочие и исходные файлы и их SHA-256 сохраняются в reference-директории. Не изменяйте её во время генерации. Для новой версии исходников создавайте новую директорию. Никаких исправлений выходных пикселей и автоматического исключения изображений нет.

## Пробная генерация

```bash
python generate_yenet_reference.py \
    --cover-dir ../datasets/BOSSbase_1.01_bmp_256x256_cover_images \
    --output-dir ../dataset_octave_test \
    --reference-dir reference_octave_checked \
    --methods wow s_uniward hill --bpp 0.2 --limit 100 \
    --preprocess prepared --duplicate-policy group --seed 42
```

Это 100 cover + 300 stego, с разбиением 40/10/50. Только после успешного теста — полный запуск:

```bash
set -o pipefail
python generate_yenet_reference.py \
    --cover-dir ../datasets/BOSSbase_1.01_bmp_256x256_cover_images \
    --output-dir ../dataset_octave_02 \
    --reference-dir reference_octave_checked \
    --methods wow s_uniward hill --bpp 0.2 \
    --preprocess prepared --duplicate-policy group --seed 42 \
    2>&1 | tee ../generation_octave_02.log
```

В полном режиме требуется 10000 BOSS; при `--bows-dir` также 10000 BOWS2. BOSS split 4000/1000/5000, BOWS2 только train. `--bpp 0.2 0.4` создаёт отдельные условия, с одним cover для всех условий. `--augment` (с BOWS2) сохраняет 8 согласованных преобразований train. Для обучения каждого метода/payload отдельно выбирайте соответствующие строки `pairs.csv`.

При прерывании повторите в точности ту же команду с `--resume` (перед `2>&1`). Полностью завершённые source checkpoints будут проверены по хешам и использованы повторно. Незавершённый source повторяется с прежними seed. Если параметры/исходники/версия окружения изменились, возобновление будет отклонено. Не смешивайте strict/checked, старые версии, BPP и разные split в одной выходной папке. Тест с `--limit` нельзя возобновить как полный запуск. Бэкенд запускает один Octave-процесс на весь запуск, при ошибке печатает контекст и останавливается.

## Оригиналы 512 × 512

Если происхождение текущего 256x256 BOSS неизвестно, лучше подготовить исходные BOSSbase 1.01 и BOWS2 одинаковым способом. Octave image imresize bicubic с antialiasing=true (близкий аналог MATLAB imresize по умолчанию, не гарантируется побитовое совпадение):

```bash
python prepare_covers_octave.py --input-dir ../datasets/BOSSbase_1.01 --output-dir ../datasets/BOSSbase_octave_256
```

Для BOWS2 аналогично. Скрипт проверяет 512x512 uint8, сохраняет PGM, имена относительно корня и preprocess.json. Прерванное уменьшение нужно повторить в новой папке; resume относится только к генерации stego. Перед использованием проверьте status=complete в preprocess.json. Для полного протокола с исходным MATLAB preprocessing предпочтительно использовать оригинальные данные и MATLAB, если он доступен.

## Проверка завершения

```bash
cat ../dataset_octave_02/config.json
cat ../dataset_octave_02/statistics.json
cat ../dataset_octave_02/duplicate_report.json
```

Ожидается status=complete; по 10000 пар на метод при одном payload; 4000/1000/5000 BOSS; max_payload_error <= 0.0002 при 0.2 bpp; направления +1/-1 приблизительно сбалансированы. Энтропия — расчётное среднее, не фактически извлечённое сообщение. `pairs.csv` публикуется только после завершения всех пар. Точные дубликаты объединяются по хешам, это отклонение от обычного случайного разбиения. Оно не исключает близких дубликатов, утечек в DataLoader, ошибок оценки модели.

## Что проверено при подготовке архива

- Подготовка всех трёх предоставленных исходников в strict и checked.
- Python compile, тесты возобновления, целостности, проверки пар, дубликатов и энтропии с имитацией backend.
- Тест JSON-протокола и закрытия постоянного процесса с имитацией Octave.
- Реальный Octave не установлен в среде подготовки архива, apt update не смог разрешить адрес репозитория. Реальный smoke-test и полная генерация на BOSSbase не выполнены. Их нужно запустить у пользователя до полной генерации. При ошибке сохраните полный traceback и stderr Octave.
