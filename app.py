from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).parent / "models" / "heart_disease_model.joblib"

NUMERIC = {
    "age": ("Вік, років", (18, 100), True),
    "trestbps": ("Артеріальний тиск у спокої, мм рт. ст.", (70, 250), False),
    "chol": ("Холестерин сироватки, мг/дл", (100, 700), False),
    "thalch": ("Максимальна ЧСС під час навантаження, уд/хв", (60, 230), False),
    "oldpeak": ("Депресія сегмента ST під час навантаження, мм", (-3, 10), False),
}

CATEGORICAL = {
    "sex": ("Стать", {"1": ("Male", "чоловіча"), "2": ("Female", "жіноча")}, True),
    "cp": ("Тип болю в грудях", {
        "1": ("typical angina", "типова стенокардія"),
        "2": ("atypical angina", "атипова стенокардія"),
        "3": ("non-anginal", "неангінозний біль"),
        "4": ("asymptomatic", "безсимптомно")}, True),
    "fbs": ("Цукор натще > 120 мг/дл", {"1": ("yes", "так"), "2": ("no", "ні")}, False),
    "restecg": ("ЕКГ у спокої", {
        "1": ("normal", "норма"),
        "2": ("st-t abnormality", "аномалія ST-T"),
        "3": ("lv hypertrophy", "гіпертрофія лівого шлуночка")}, False),
    "exang": ("Стенокардія під час навантаження", {"1": ("yes", "так"), "2": ("no", "ні")}, False),
    "slope": ("Нахил сегмента ST на піку навантаження", {
        "1": ("upsloping", "висхідний"),
        "2": ("flat", "плоский"),
        "3": ("downsloping", "низхідний")}, False),
    "ca": ("Кількість уражених великих судин за флюороскопією", {
        "0": ("0", "0"), "1": ("1", "1"), "2": ("2", "2"), "3": ("3", "3")}, False),
    "thal": ("Талієвий тест (сцинтиграфія)", {
        "1": ("normal", "норма"),
        "2": ("fixed defect", "фіксований дефект"),
        "3": ("reversable defect", "оборотний дефект")}, False),
}

ORDER = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
         "thalch", "exang", "oldpeak", "slope", "ca", "thal"]
SKIP_HINT = " [Enter — невідомо]"


def ask_numeric(prompt: str, bounds: tuple, required: bool):
    while True:
        raw = input(f"{prompt}{'' if required else SKIP_HINT}: ").strip().replace(",", ".")
        if not raw and not required:
            return np.nan
        try:
            value = float(raw)
        except ValueError:
            print("  ✗ Введіть число.")
            continue
        if not bounds[0] <= value <= bounds[1]:
            print(f"  ✗ Значення має бути в межах {bounds[0]}–{bounds[1]}.")
            continue
        return value


def ask_categorical(prompt: str, options: dict, required: bool):
    menu = ", ".join(f"{code} — {label}" for code, (_, label) in options.items())
    while True:
        raw = input(f"{prompt} ({menu}){'' if required else SKIP_HINT}: ").strip()
        if not raw and not required:
            return np.nan
        if raw in options:
            return options[raw][0]
        print(f"  ✗ Допустимі значення: {', '.join(options)}.")


def ask_patient() -> dict:
    patient = {}
    for name in ORDER:
        if name in NUMERIC:
            patient[name] = ask_numeric(*NUMERIC[name])
        else:
            patient[name] = ask_categorical(*CATEGORICAL[name])
    return patient


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit(f"Модель не знайдено: {MODEL_PATH}\n"
                         "Спочатку виконайте ноутбук heart_disease_analysis.ipynb.")
    bundle = joblib.load(MODEL_PATH)
    model, threshold = bundle["model"], bundle["threshold"]

    print("=" * 64)
    print("  Оцінка ризику серцево-судинних захворювань (ССЗ)")
    print(f"  Модель: {bundle['model_name']}, поріг ризику: {threshold:.2f}")
    print("=" * 64)

    while True:
        print("\nВведіть клінічні показники пацієнта:")
        patient = ask_patient()
        X = pd.DataFrame([patient]).reindex(columns=bundle["features"])
        proba = float(model.predict_proba(X)[0, 1])
        verdict = "ВИСОКИЙ" if proba >= threshold else "НИЗЬКИЙ"
        unknown = [n for n in ORDER if pd.isna(patient[n])]

        print("\n" + "-" * 64)
        print(f"  Ймовірність ССЗ за моделлю: {proba:.1%}")
        print(f"  Ризик ССЗ: {verdict}")
        if verdict == "ВИСОКИЙ":
            print("  Рекомендація: зверніться до кардіолога для поглибленого обстеження.")
        if unknown:
            print(f"  Не вказано: {', '.join(unknown)} — прогноз менш точний.")
        print("  Увага: прогноз моделі не є медичним діагнозом.")
        print("-" * 64)

        if input("\nОцінити ще одного пацієнта? (т/н): ").strip().lower() not in {"т", "так", "y", "yes"}:
            break


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nРоботу завершено.")
