"""14 landscape A4 sheets. Real-size cutouts for B1.4 and test journal."""

import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from prototype import layout as b
from prototype.paper import (
    GOLD,
    ICE,
    INK,
    LINE,
    MUTED,
    PAPER,
    SAND,
    SEA,
    SOOT,
    WHITE,
    Sheet,
    dec,
)

from .layout import GASKETS, LABEL, PLATES, ROOT, datum, gasket, screen, sheet_table

PDF = Path("output/pdf/AIR-A-B1.4-workshop.pdf")
OSHA = "https://www.osha.gov/laws-regs/regulations/standardnumber/1910/1910.212"
NOCTUA = "https://www.noctua.at/en/support/faqs/microcontroller-guide-pwm-setup-and-rpm-monitoring"


def cover(s, root, mass):
    s.head(
        "Боковой выход B   /   Опыт на опоре",
        "Управление высотой через боковые щели",
        "ДО ИСПЫТАНИЙ",
    )
    s.text(
        14,
        39,
        269,
        "Две группы каналов изгибаются в разные стороны. Сменная вставка открывает одну группу или обе сразу.",
        11.7,
    )
    s.image(14, 46, 181, root / "views" / "Q4-G4P.png")
    s.kicker(14, 145, "Слева направо")
    s.text(
        14,
        152,
        181,
        "Рамка M848 имитирует щель между лепестками. Синяя кассета Q4 скрывает лопасти от прямого взгляда. Оранжевая вставка G4P открывает две крайние полосы. За ней расположен переходник B.",
        10.0,
        4.9,
        bottom=166,
    )
    s.kicker(204, 50, "Первый опыт")
    s.text(
        204,
        58,
        79,
        f"Начните с T3. Пробник весит около {dec(mass['T3'], 1)} г по расчёту слайсера. Нужны только образец и карточка с полосами.",
        10.2,
        5.2,
        bottom=80,
    )
    s.line(204, 85, 283, 85, LINE)
    s.kicker(204, 93, "Что печатать")
    s.text(
        204,
        101,
        79,
        "02   Проверка T3 без питания\n03   Монтаж и подбор кассет\n04   Тяга и слышимость\n05–07   Вставки для Q4\n08–10   Вставки для Q5\n11–13   Вставки для Q8\n14   Журнал серии",
        10.1,
        5.75,
        bottom=140,
    )
    s.text(
        204,
        151,
        79,
        "Масштаб шаблонов 1:1. Формат A4 по горизонтали. Печать в 100% без подгонки.",
        9.6,
        4.8,
        "M",
        SEA,
        bottom=166,
    )
    s.rect(14, 172, 269, 17, SAND)
    s.text(
        19,
        179,
        259,
        f"Только для неподвижного стенда B1.3. Одна Q4 требует около {dec(mass['Q4'])} г PLA. Перед полётом потребуется другая конструкция. Фактические силы, уровень шума, герметичность вставок и прочность деталей ещё не измерены.",
        9.85,
        4.9,
        "M",
        INK,
        bottom=186,
    )


def front(s, code, x, y, scale=1.0, holes=True):
    spec = screen(code)
    a = spec.profile
    w, h = a.width * scale, a.height * scale
    u, v = x + w / 2, y + h / 2
    s.rect(x, y, w, h, PAPER, INK, 0.24)
    for i, (lo, hi) in enumerate(spec.bank.intervals):
        for k in range(a.count):
            p, q = spec.slot(i, 0.0, k)
            s.rect(
                u + lo * scale,
                v - q * scale,
                (hi - lo) * scale,
                (q - p) * scale,
                WHITE,
                INK,
                0.19,
            )
    if holes:
        for j, z in spec.axes:
            s.disk(u + j * scale, v - z * scale, b.HOLE * 0.5 * scale, WHITE, INK, 0.19)
    return w, h


def section(s, x, y, index):
    spec = screen("T3")
    a = spec.profile
    s.rect(x, y, a.length, a.height, ICE, INK, 0.2)
    t = np.linspace(0.0, a.length, 129)
    for k in range(a.count):
        lower, upper = np.array([spec.slot(index, l, k) for l in t]).T
        coords = [(x + l, y + a.height / 2 - h) for l, h in zip(t, upper)]
        coords += [(x + l, y + a.height / 2 - h) for l, h in zip(t[::-1], lower[::-1])]
        s.path(coords, WHITE, INK, 0.19)
    s.line(
        x + a.length / 2,
        y - 1,
        x + a.length / 2,
        y + a.height + 1,
        SEA,
        0.15,
        dash=[2, 1],
    )


def sample(s, root):
    s.head(
        "T3   /   Контрольная деталь", "Два изгиба и одна перегородка", "СЕЧЕНИЯ   1:1"
    )
    s.text(
        14,
        39,
        268,
        "Проверьте непрерывность бокового разделителя и отсутствие прямого просвета с обеих сторон.",
        11.4,
    )
    s.image(14, 47, 84, root / "views" / "T3.png")
    s.kicker(111, 55, "Снаружи")
    s.kicker(174, 55, "Слева   /   P")
    s.kicker(235, 55, "Справа   /   M")
    w, h = front(s, "T3", 111, 63)
    section(s, 174, 63, 0)
    section(s, 235, 63, 1)
    s.vdim(63, 63 + h, 111, 105, "39")
    s.hdim(111, 111 + w, 63 + h, 110, "39,8")
    s.hdim(174, 214, 102, 110, "40")
    s.hdim(235, 275, 102, 110, "40")
    s.kicker(14, 125, "01   /   Проверка в слайсере")
    s.kicker(106, 125, "02   /   Прямой просвет")
    s.kicker(198, 125, "03   /   Проверка формы")
    for x, txt in [
        (
            14,
            "Основание 39,8 × 39, высота 40. STL уже повёрнут. Проверьте три щели в каждой половине, перемычку 1,2 и удаляемость поддержек. В расчёте слои по 0,2.",
        ),
        (
            106,
            "Поставьте за образцом яркую матовую карточку с контрастными полосами. Закройте обходной свет. Посмотрите сверху, снизу и по диагонали. Повторите с обратной стороны.",
        ),
        (
            198,
            "Проверьте зазор 7 и шаг 8,2 у обоих торцов. Для контроля внутренней вершины разрежьте отдельный пробник после печати либо осмотрите деталь на половине высоты.",
        ),
    ]:
        s.text(x, 133, 84, txt, 9.8, 4.85, bottom=162)
    s.line(14, 166, 283, 166, LINE)
    s.rule(14, 180)
    s.text(
        127,
        174,
        156,
        "В середине изгиб смещает канал на 9,2 мм. Запас перекрытия равен 2,2 мм, при отклонениях кромок до 0,5 мм остаётся 1,2 мм. Различимый рисунок, щели между слоями и сильные блики требуют доработки.",
        9.7,
        4.85,
        bottom=189,
    )


def mount(s, root, mass):
    s.head(
        "Смена деталей   /   Вентилятор отключён",
        "Как установить вставку и кассету",
        "СТОРОНА B",
    )
    s.image(14, 39, 126, root / "views" / "Q4.png")
    s.kicker(14, 104, "Q4   /   Вид снаружи")
    s.text(
        14,
        112,
        126,
        "По краям выходы ниже, в центре выше. Скошенный угол вставки должен оказаться вверху слева, если смотреть снаружи. Для Q8 проверьте у левого края нижнюю группу щелей.",
        9.6,
        4.8,
        bottom=132,
    )
    s.kicker(149, 41, "Порядок от переходника к комнате")
    s.text(
        149,
        49,
        134,
        "01   Отключите питание и дождитесь полной остановки. На лицевой стороне A оставьте кассету Q и прокладку G1.",
        10.0,
        4.9,
        bottom=64,
    )
    s.text(
        149,
        69,
        134,
        "02   На стороне B снимите рамку, кассету и G1. Вместо G1 установите одну вставку. Её толщина после сборки 0,50 мм. Сверьте окна с полосами до затяжки.",
        10.0,
        4.9,
        bottom=87,
    )
    s.text(
        149,
        93,
        134,
        "03   Установите кассету и M848 либо M648. Для узла с рамкой используйте штатные М3×60 с шайбами без проставок W. Сохраните одинаковые рамки на двух концах.",
        10.0,
        4.9,
        bottom=110,
    )
    s.text(
        149,
        116,
        134,
        "04   Проверьте кромки, прилегание и фиксацию. При прогибе листа, утечке, касании лопастей или дребезге остановите опыт.",
        10.0,
        4.9,
        bottom=132,
    )
    x0 = [18, 41, 148, 185, 224]
    s.rect(14, 135, 269, 7, INK)
    for x, txt in zip(x0, ["КОД", "ГЕОМЕТРИЯ", "ПРОХОД, СМ²", "PLA, Г", "ВСТАВКИ"]):
        s.label(x, 140, txt, 8.2, "K", WHITE)
    for j, code in enumerate(k for k in PLATES if k != "T3"):
        y = 142 + j * 7.8
        if j % 2 == 0:
            s.rect(14, y, 269, 7.8, PAPER)
        suffix = {"S0": "G1", "Q4U": "G1 или G4N", "S4": "G4P / M / N"}.get(
            code, "G" + code[1] + "P / M / N"
        )
        for x, txt, f in zip(
            x0,
            [
                code,
                LABEL[code],
                dec(screen(code).free_mm2 / 100, 2),
                dec(mass[code], 2),
                suffix,
            ],
            ["K", "R", "C", "C", "C"],
        ):
            s.label(x, y + 5.25, txt, 9.0, f, SOOT)


def experiment(s):
    s.head(
        "План измерений   /   Сначала широкий проём",
        "Как проверить смену направления",
        "НА ОПОРЕ",
    )
    s.text(
        14,
        39,
        269,
        "Направление реакции определяет измеритель силы. Буквы P и M обозначают выбор каналов.",
        11.4,
    )
    s.kicker(14, 51, "Последовательность")
    rows = [
        ("01", "S0 и Q с G1", "Измерьте смещение нуля и исходную реакцию с M848."),
        (
            "02",
            "Q4 + G4N",
            "Обе группы открыты. Запишите остаточную силу по Z и момент крена.",
        ),
        (
            "03",
            "Q4 + G4P / G4M",
            "Обороты подберите отдельно. Сравните знак Z и шум при одинаковой Fx.",
        ),
        (
            "04",
            "S4 + G4P / G4M",
            "Проверьте влияние самого перекрытия на прямых каналах.",
        ),
        (
            "05",
            "Q4U + G4N",
            "Сравните с Q4 + G4N, сохраняя три перегородки и ту же площадь.",
        ),
        (
            "06",
            "Повтор с M648",
            "Сохраните положение опоры и микрофона. Для узкой щели нужна новая серия.",
        ),
    ]
    for j, (code, title, txt) in enumerate(rows):
        y = 56 + j * 14.1
        if j % 2 == 0:
            s.rect(14, y, 139, 14.1, PAPER)
        s.label(17, y + 5.8, code, 8.4, "K", SEA)
        s.label(25, y + 5.8, title, 9.0, "B", INK, limit=37)
        s.text(63, y + 5.6, 87, txt, 8.85, 4.1, bottom=y + 12)
    s.kicker(161, 51, "Что должно получиться")
    s.text(
        161,
        59,
        122,
        "Для расчётной коррекции высоты на 30 мН четырьмя одинаковыми каналами каждый должен дать минимум 7,5 мН вверх и вниз с учётом ошибки. Это эквивалент веса 0,765 г. Требуются два раздельных измерения.",
        9.7,
        4.8,
        bottom=80,
    )
    s.text(
        161,
        86,
        122,
        "Сначала найдите общий диапазон горизонтальной силы Fx. Возьмите достижимую точку, например 10 или 20 мН. Не меняйте её между P и M. Запишите также Fy, Fz, характер звука и потребление.",
        9.7,
        4.8,
        bottom=107,
    )
    s.text(
        161,
        113,
        122,
        "При фоне 25 дБА и прибавке до 1 дБ доля одного из четырёх равных независимых источников ограничена 13,11 дБА в точке уха. Телефон без калибровки подтвердить этот уровень не сможет.",
        9.7,
        4.8,
        bottom=138,
    )
    s.rect(14, 146, 269, 30, SAND)
    s.kicker(18, 153, "Перед подачей питания", GOLD)
    s.text(
        18,
        160,
        260,
        "Закрепите весь узел и защитное ограждение, исключите доступ к вращающимся частям и вылет деталей. Проверьте отдельное отключение питания. На вентиляторе Noctua потеря сигнала PWM может дать полные обороты. Для каждой замены отключайте питание физически. Проводите опыты вдали от людей и без гелиевой камеры.",
        9.65,
        4.8,
        bottom=172,
    )
    s.link(14, 185, "OSHA 1910.212  ·  Ограждение оборудования", OSHA, 9.0)
    s.link(161, 185, "Noctua  ·  Сигнал управления и частота вращения", NOCTUA, 9.0)


def outline(s, code, stats):
    key = code[2]
    n = int(code[1])
    label = {"P": "первая группа", "M": "зеркальная группа", "N": "обе группы"}[key]
    s.head(
        f"Q{n}   /   Вид снаружи   /   Шаблон в масштабе 1:1",
        f"{code}   /   {label}",
        "A4   ·   100%",
    )
    text = "Срезанный угол слева вверху. Четыре отверстия Ø3,8. Толщина после установки 0,50 мм. Все линии реза сплошные."
    s.text(14, 39, 269, text, 10.2)
    x, y = 42.5, 58.0
    mid = x + b.FRAME_W / 2
    v = y + b.FRAME_H / 2
    s.path([(mid + a, v - z) for a, z in datum()], None, INK, 0.18)
    for a, z in b.AXES:
        s.disk(mid + a, v - z, b.HOLE / 2, None, INK, 0.18)
    for lo, hi in gasket(code):
        s.rect(mid + lo, v - b.ACTIVE_H * 0.5, hi - lo, b.ACTIVE_H, None, INK, 0.18)
    s.hdim(x, x + b.FRAME_W, y, y - 7.2, "212")
    s.vdim(y, y + b.FRAME_H, x, x - 8, "80")
    s.vdim(y + 2.4, y + b.FRAME_H - 2.4, x + b.FRAME_W, 263, "75,2")
    s.kicker(14, 151, "Проверка масштаба")
    s.rule(14, 162)
    s.text(
        14,
        178,
        112,
        "Проверьте ширину 212 и высоту 80. Режьте по оси линии, сначала внутренние окна. Отметьте код на боковом поле детали.",
        9.4,
        4.6,
        bottom=189,
    )
    s.kicker(140, 151, "Какие полосы открыты")
    s.kicker(231, 151, "Проход")
    spec = screen("Q" + code[1])
    seq = spec.bank.signs
    left = 140.0
    for i, (low, high) in enumerate(spec.bank.intervals):
        val = "P" if seq[i] > 0 else "M"
        active = key in ("N", val)
        x = left + 82 * (0.5 + low / b.ACTIVE_W)
        width = 82 * (high - low) / b.ACTIVE_W
        s.rect(
            x, 155, width, 10, ICE if active else PAPER, SEA if active else LINE, 0.2
        )
        s.label(
            x + width / 2, 161.4, str(i + 1), 9.0, "K", SEA if active else MUTED, "c"
        )
        if active:
            s.line(x, 166.6, x + width, 166.6, SEA, 0.95)
    s.label(231, 161, dec(stats["open_slot_mm2"] / 100, 2) + " см²", 12, "B", INK)
    s.label(231, 166.5, dec(stats["share_pct"], 2) + " %", 8.5, "C", MUTED)
    s.text(
        140,
        178,
        143,
        "Подчёркнуты открытые полосы, счёт слева направо. Площадь указана по совпадению окон со щелями. DXF и SVG повторяют тот же контур в миллиметрах.",
        9.4,
        4.6,
        bottom=189,
    )


def journal(s):
    s.head(
        "Журнал   /   Распечатать по листу на блок",
        "Четыре запуска на одну пару",
        "БЛОК   ____",
    )
    s.text(
        14,
        39,
        269,
        "Внесите порядок из plan.json. До и после каждого запуска запишите фон, между ними два соседних рабочих окна.",
        10.8,
    )
    for x, w, label in [
        (14, 55, "Тест"),
        (74, 47, "Маска"),
        (126, 43, "Fx, мН"),
        (174, 50, "Прибор"),
        (230, 53, "Точка, м"),
    ]:
        length = s.label(x, 49, label, 9.1, "B", SOOT)
        s.line(x + length + 3, 49.4, x + w, 49.4, LINE)
    x = [14, 27, 51, 75, 100, 120, 142, 164, 186, 208, 231, 254, 283]
    hdr = [
        "№",
        "Код",
        "Окно",
        "Старт, с",
        "Δt, с",
        "Fx",
        "Fy",
        "Fz",
        "Вт",
        "об/мин",
        "дБА",
        "Метка",
    ]
    top = 56.0
    s.rect(14, top, 269, 7.4, INK)
    for a, d, h in zip(x, x[1:], hdr):
        s.label(0.5 * (a + d), top + 5.1, h, 8.1, "K", WHITE, "c", d - a - 1)
    for i in range(16):
        y = top + 7.4 + i * 6.55
        if (i // 4) % 2 == 0:
            s.rect(14, y, 269, 6.55, PAPER)
        s.label(20.5, y + 4.6, str(1 + i // 4), 8.2, "C", MUTED, "c")
        s.label(
            63, y + 4.6, ["фон 1", "ход 1", "ход 2", "фон 2"][i % 4], 8.2, "C", INK, "c"
        )
        s.line(
            14,
            y + 6.55,
            283,
            y + 6.55,
            MUTED if i % 4 == 3 else LINE,
            0.23 if i % 4 == 3 else 0.12,
        )
    for xx in x:
        s.line(xx, top + 7.4, xx, top + 7.4 + 6.55 * 16, LINE, 0.15)
    s.text(
        14,
        176,
        269,
        "Окна одной длины от 120 с. Силы по осям в мН до вычитания нуля. Длительность Δt в секундах. Уровень LAeq в дБА. В столбце «Метка» укажите чистую запись, тон, вибрацию, внешнюю помеху или отсутствие проверки. Перенесите значения в measurements.csv, данные приборов и допуски в setup.json. Прогрев, выбег и замену деталей в окна не включайте.",
        9.25,
        4.4,
        bottom=189,
    )


def build(root=ROOT, target=PDF):
    with (root / "slicing.csv").open(encoding="utf-8") as f:
        mass = {r["code"]: float(r["mass_g"]) for r in csv.DictReader(f)}
    s = Sheet(
        target,
        5 + len(GASKETS),
        "AIR-A · Сменные каналы B1.4 и шаблоны 1:1",
        "СТЕНД B1.4",
    )
    cover(s, root, mass)
    sample(s, root)
    mount(s, root, mass)
    experiment(s)
    for stats in sheet_table():
        outline(s, stats["code"], stats)
    journal(s)
    s.save()


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--pdf", type=Path, default=PDF)
    args = cli.parse_args()
    build(args.root, args.pdf)
