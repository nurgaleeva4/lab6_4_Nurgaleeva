# Лабораторная работа №6. Создание и использование генеративных моделей

ФИО: Нургалеева Кристина Альбертовна
Номер зачетной книжки: 230354
Вариант: 4

## Параметры варианта 4

Fashion-MNIST 28×28, z_dim = 32, β = 0.5, MLP-GAN с label smoothing 0.1, акцент: баланс rec/kld. VAE 30 эпох, GAN 50 эпох, батч 128, seed 42, KID на 2000 сэмплах.

## Окружение и запуск

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    jupyter nbconvert --to notebook --execute lab6_4_Nurgaleeva.ipynb

Датасет скачивается автоматически в data/ (в репозиторий не попадает). torchmetrics и torch-fidelity входят в requirements по методичке; ноутбук считает KID на признаках собственного CNN и их не использует. Версии: seed 42, torch 2.14.0, torchvision 0.29.0, numpy 2.5.3, matplotlib 3.11.2. Если запускали в Colab, фактические версии записаны в results/report.json.

## Структура

- lab6_4_Nurgaleeva.ipynb: ноутбук (VAE, интерполяция, GAN, коллапс режимов, метрики, бонус, выводы)
- requirements.txt: зависимости
- .gitignore: data/, checkpoints/, *.pt, *.npz и служебные файлы
- results/report.json: метрики и параметры запуска (создаётся при запуске)
- checkpoints/vae.pt: чекпоинт VAE (создаётся при запуске, не коммитится)

## Результаты

Запуск в Google Colab на CPU, seed 42. Фактические версии: torch 2.14.1, torchvision 0.29.1, numpy 2.4.6 (в requirements.txt версии из методички, версии запуска записаны в results/report.json).

VAE (z = 32, β = 0.5, 30 эпох): rec 219.5, kld 17.3, вклад β·kld 3.8 % потери, активных размерностей 8 из 32. Реконструкция на тесте: MSE 10.01, BCE 220.1 на объект (z = μ).

Метрики генерации (N = 2000, KID на признаках собственного CNN, точность CNN 87.3 %):

    Модель                 KID      precision  recall  охват классов
    VAE                    0.0283   0.92       0.45    10/10
    GAN (обычный)          0.0654   0.71       0.04    6/10
    GAN (только класс 0)   0.1303   0.93       0.00    2/10
    GAN (1 эпоха)          0.1037   0.98       0.00    3/10

Коллапс режимов проявляется как высокая precision при нулевом recall и охвате 2 классов из 10. Обычный GAN сам частично теряет моды. Бонус: β-VAE (β = 0.1, 0.5, 1.0, 2.0) показывает компромисс rec и kld, лучший KID при β = 0.5 (тенденция, один seed на β); label smoothing заметного эффекта не дал. Выводы и графики в ноутбуке.
