
import cv2
import mediapipe as mp
import random
import time
import os
import wave
import pyaudio
import subprocess

from collections import Counter
from pydub import AudioSegment
from huggingface_hub import hf_hub_download
from mediapipe.tasks.python import BaseOptions, vision



# 基本設定

SOUND_DIR = "sounds"
os.makedirs(SOUND_DIR, exist_ok=True)

MAX_GAMES = 10

HANDS = {
    "グー": "✊",
    "チョキ": "✌️",
    "パー": "✋"
}

GESTURE_MAP = {
    "Closed_Fist": "グー",
    "Victory": "チョキ",
    "Open_Palm": "パー"
}


# 音声ファイルの作成

def create_voice():

    voice_texts = {
        "janken": "じゃんけん、ぽん！",
        "aiko": "あいこでしょ！",
        "win": "あなたの勝ち！",
        "lose": "あなたの負け！"
    }

    for name, text in voice_texts.items():

        wav_path = os.path.join(
            SOUND_DIR, name + ".wav"
        )

        aiff_path = os.path.join(
            SOUND_DIR, name + ".aiff"
        )

        print("音声を作成中:", text)

        subprocess.run(
            [
                "say",
                "-v", "Eddy",
                "-o", aiff_path,
                text
            ],
            check=True
        )

        audio = AudioSegment.from_file(
            aiff_path,
            format="aiff"
        )

        audio.export(
            wav_path,
            format="wav"
        )

        os.remove(aiff_path)

        size = os.path.getsize(wav_path)

        if size <= 1000:
            raise RuntimeError(
                name + ".wav の作成に失敗しました。"
            )

        print(
            name + ".wav 作成完了：",
            size,
            "bytes"
        )

    print("音声ファイルの準備が完了しました！")


# 音声の再生

def play_sound(name):

    sound_path = os.path.join(
        SOUND_DIR, name + ".wav"
    )

    wf = wave.open(sound_path, "rb")

    audio = pyaudio.PyAudio()

    stream = audio.open(
        format=audio.get_format_from_width(
            wf.getsampwidth()
        ),
        channels=wf.getnchannels(),
        rate=wf.getframerate(),
        output=True
    )

    data = wf.readframes(1024)

    while data:
        stream.write(data)
        data = wf.readframes(1024)

    stream.stop_stream()
    stream.close()

    audio.terminate()
    wf.close()


# ジェスチャー認識モデルの準備

def create_recognizer():

    print("ジェスチャー認識モデルを準備中...")

    model_path = hf_hub_download(
        repo_id="litert-community/MediaPipe-GestureRecognizer",
        filename="gesture_recognizer.task"
    )

    options = vision.GestureRecognizerOptions(
        base_options=BaseOptions(
            model_asset_path=model_path
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1
    )

    recognizer = vision.GestureRecognizer.create_from_options(
        options
    )

    return recognizer


# カメラによる手の認識

def recognize_hand(cap, recognizer):

    print("カメラに手を向けてください！")
    print("グー・チョキ・パーのどれかを作ってください。")

    predictions = []

    start_time = time.time()
    last_sample_time = 0

    while (
        len(predictions) < 20
        and time.time() - start_time < 5
    ):

        ret, frame = cap.read()

        if not ret:
            continue

        current_time = time.time()

        # 約0.15秒ごとに認識する
        if current_time - last_sample_time < 0.15:
            continue

        last_sample_time = current_time

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            time.monotonic() * 1000
        )

        result = recognizer.recognize_for_video(
            mp_image,
            timestamp_ms
        )

        if result.gestures:

            gesture = result.gestures[0][0]

            category = gesture.category_name
            score = gesture.score

            if (
                category in GESTURE_MAP
                and score >= 0.6
            ):

                predictions.append(
                    GESTURE_MAP[category]
                )

    # 認識結果を集計
    if len(predictions) >= 13:

        most_common = Counter(
            predictions
        ).most_common(1)

        hand, count = most_common[0]

        if count >= 13:

            print("あなたの手を認識しました！")

            return hand

    print("手を認識できませんでした。")
    print("もう一度手を作ってください。")

    return None


# じゃんけんの判定

def judge(player, pc):

    if player == pc:
        return "あいこ"

    elif (
        (player == "グー" and pc == "チョキ")
        or
        (player == "チョキ" and pc == "パー")
        or
        (player == "パー" and pc == "グー")
    ):
        return "勝ち"

    else:
        return "負け"


# 結果の表示

def show_result(player, pc):

    print()
    print("========== 結果 ==========")

    print(
        "あなた：",
        HANDS[player],
        player
    )

    print(
        "PC：",
        HANDS[pc],
        pc
    )

    print("==========================")


# 勝敗記録の表示

def show_statistics(
    game_count,
    win_count,
    lose_count,
    draw_count
):

    # 勝率を計算
    if game_count > 0:

        win_rate = (
            win_count / game_count * 100
        )

    else:
        win_rate = 0

    print()
    print("==============================")
    print("          GAME OVER")
    print("==============================")

    print("試合数：", game_count, "回")

    print()

    print("勝ち：", win_count, "回")
    print("負け：", lose_count, "回")
    print("あいこ：", draw_count, "回")

    print()

    print(
        "勝率：{:.1f}%".format(win_rate)
    )

    print("==============================")


# メイン処理

def main():

    print()
    print("==============================")
    print("       カメラじゃんけん")
    print("==============================")
    print()

    # 音声ファイルを作成
    create_voice()

    # ジェスチャー認識モデルを準備
    recognizer = create_recognizer()

    # カメラを起動
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("カメラを起動できませんでした。")

        recognizer.close()
        return

    # 勝敗記録
    win_count = 0
    lose_count = 0
    draw_count = 0

    # 試合数
    game_count = 0

    # 試合内のじゃんけん回数
    round_count = 0

    try:

        print()
        print("ゲームスタート！")
        print("全", MAX_GAMES, "試合です！")

        while game_count < MAX_GAMES:

            print()
            print("------------------------------")
            print("GAME", game_count + 1, "/", MAX_GAMES)
            print("------------------------------")

            # 試合の最初か、あいこの後かで音声を変更
            if round_count == 0:
                play_sound("janken")
            else:
                play_sound("aiko")

            # 手を認識できるまで繰り返す
            player = None

            while player is None:

                player = recognize_hand(
                    cap,
                    recognizer
                )

            # PCの手をランダムに決定
            pc = random.choice(
                list(HANDS.keys())
            )

            # 勝敗を判定
            result = judge(player, pc)

            # 結果を表示
            show_result(player, pc)

            # あいこの場合
            if result == "あいこ":

                draw_count += 1
                round_count += 1

                print("あいこ！もう一度！")

                continue

            # 勝ちの場合
            elif result == "勝ち":

                win_count += 1

                print("🎉 あなたの勝ち！")

                play_sound("win")

            # 負けの場合
            elif result == "負け":

                lose_count += 1

                print("あなたの負け！")

                play_sound("lose")

            # 勝ち負けが決まったら1試合終了
            game_count += 1

            # 次の試合に向けてリセット
            round_count = 0

            # 現在の成績を表示
            print()
            print("========== 現在の成績 ==========")

            print(
                "試合数：",
                game_count,
                "/",
                MAX_GAMES
            )

            print("勝ち：", win_count, "回")
            print("負け：", lose_count, "回")
            print("あいこ：", draw_count, "回")

            print(
                "残り試合：",
                MAX_GAMES - game_count,
                "回"
            )

            print("===============================")

    finally:

        # カメラとモデルを終了
        cap.release()
        recognizer.close()

        print()
        print("カメラを終了しました。")

    # 10試合終了後に最終結果を表示
    show_statistics(
        game_count,
        win_count,
        lose_count,
        draw_count
    )


# プログラムの実行

if __name__ == "__main__":

    main()
