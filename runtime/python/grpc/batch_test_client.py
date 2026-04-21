import os
import sys
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/../../..'.format(ROOT_DIR))
sys.path.append('{}/../../../third_party/Matcha-TTS'.format(ROOT_DIR))
import logging
import argparse
import torchaudio
import cosyvoice_pb2
import cosyvoice_pb2_grpc
import grpc
import torch
import numpy as np
import time
import soundfile as sf

from cosyvoice.utils.file_utils import load_wav
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Barrier, Lock

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(message)s')

TARGET_SR = 24000


def percentile(data, p):
    """计算分位数"""
    if len(data) == 0:
        return 0
    return np.percentile(data, p)


def build_request(args, prompt_audio_bytes):

    request = cosyvoice_pb2.Request()

    if args.mode == 'zero_shot':

        zero_shot_request = cosyvoice_pb2.zeroshotRequest()

        zero_shot_request.tts_text = args.tts_text
        zero_shot_request.prompt_text = args.prompt_text
        zero_shot_request.prompt_audio = prompt_audio_bytes
        zero_shot_request.stream = args.stream

        request.zero_shot_request.CopyFrom(zero_shot_request)

    elif args.mode == 'zero_shot_by_id':

        req = cosyvoice_pb2.zeroshotByIdRequest()

        req.tts_text = args.tts_text
        req.spk_id = args.spk_id
        req.stream = args.stream

        request.zero_shot_by_id_request.CopyFrom(req)

    else:

        sft_request = cosyvoice_pb2.sftRequest(
            spk_id=args.spk_id,
            tts_text=args.tts_text
        )

        request.sft_request.CopyFrom(sft_request)

    return request


def single_request(task_id, args, stub, barrier, prompt_audio_bytes):

    try:

        request = build_request(args, prompt_audio_bytes)

        barrier.wait()

        start_t = time.perf_counter()

        #response = stub.Inference(request)
        response = stub.Inference(request,timeout=300.0)

        first_packet_time = None
        chunks = []

        for r in response:

            if first_packet_time is None:
                first_packet_time = time.perf_counter()

            chunks.append(np.frombuffer(r.tts_audio, dtype=np.int16))

        end_t = time.perf_counter()

        if len(chunks) == 0:
            return {"success": False}

        full_audio = np.concatenate(chunks)

        audio_dur = len(full_audio) / TARGET_SR

        total_time = end_t - start_t

        first_fix = (first_packet_time - start_t) * 1000 if first_packet_time else 0

        rtf = total_time / audio_dur if audio_dur > 0 else 0

        if args.save_task_id is not None and task_id == args.save_task_id:

            os.makedirs(args.save_audio_dir, exist_ok=True)

            save_path = os.path.join(
                args.save_audio_dir,
                f"task_{task_id}.wav"
            )

            '''torchaudio.save(
                save_path,
                torch.from_numpy(full_audio).unsqueeze(0),
                TARGET_SR
            )'''

            audio_to_save = full_audio.astype('float32')/(2**15)
            sf.write(save_path,audio_to_save,TARGET_SR)

            logging.info(f"Audio saved: {save_path}")

        return {
            "success": True,
            "first_fix": first_fix,
            "rtf": rtf,
            "audio_dur": audio_dur
        }

    except Exception as e:

        logging.error(f"Task {task_id} failed: {str(e)}")

        return {"success": False}


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--port', type=int, default=50000)

    parser.add_argument('--mode',
                        default='sft',
                        choices=['sft', 'zero_shot', 'zero_shot_by_id'])

    parser.add_argument('--tts_text', type=str,
                        default='旅游是一种很好的放松方式，可以让我们暂时远离繁忙的工作，享受大自然的美好与宁静。')

    #parser.add_argument('--tts_text', type=str,
    #                    default='旅游是一种很好的放松方式，可以让我们暂时远离繁忙的工作。')


    parser.add_argument('--spk_id', type=str, default='spk1')

    parser.add_argument('--prompt_text', type=str,
                        default='You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。')

    #parser.add_argument('--prompt_text', type=str,
    #                    default='You are a helpful assistant.')

    parser.add_argument('--prompt_wav', type=str,
                        default='/data/code/CosyVoice/asset/zero_shot_prompt.wav')

    parser.add_argument('--stream', action='store_true')

    parser.add_argument('--total_req', type=int, default=100)

    parser.add_argument('--concurrency', type=int, default=8)

    parser.add_argument('--save_task_id', type=int, default=None)

    parser.add_argument('--save_audio_dir', type=str, default='./saved_audio')

    args = parser.parse_args()

    logging.info(f"Start benchmark total={args.total_req} concurrency={args.concurrency}")

    prompt_audio_bytes = None

    if args.mode == "zero_shot":

        prompt_speech = load_wav(args.prompt_wav, 16000)

        prompt_audio_bytes = (
            (prompt_speech.numpy() * (2**15))
            .astype(np.int16)
            .tobytes()
        )

    options = [
        ("grpc.keepalive_time_ms", 120000),
        ("grpc.keepalive_timeout_ms", 60000),
        ("grpc.http2.max_pings_without_data", 0),
        ("grpc.keepalive_permit_without_calls", 1),
        ("grpc.enable_http_proxy", 0),
    ]

    channel = grpc.insecure_channel(
        f"{args.host}:{args.port}",
        options=options
    )

    stub = cosyvoice_pb2_grpc.CosyVoiceStub(channel)

    barrier = Barrier(args.concurrency)

    results = []

    progress = 0
    progress_lock = Lock()

    start_bench = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:

        futures = [
            executor.submit(
                single_request,
                i,
                args,
                stub,
                barrier,
                prompt_audio_bytes
            )
            for i in range(args.total_req)
        ]

        for future in as_completed(futures):

            r = future.result()

            results.append(r)

            with progress_lock:

                progress += 1

                percent = progress / args.total_req * 100

                print(f"Progress: {progress}/{args.total_req} ({percent:.1f}%)")

    end_bench = time.perf_counter()

    success_results = [r for r in results if r["success"]]

    if not success_results:
        print("All requests failed.")
        return

    first_fix_list = [r["first_fix"] for r in success_results]
    rtf_list = [r["rtf"] for r in success_results]
    audio_dur_list = [r["audio_dur"] for r in success_results]

    total_audio_dur = sum(audio_dur_list)

    throughput = total_audio_dur / (end_bench - start_bench)

    avg_first_fix = sum(r['first_fix']
                            for r in success_results) / len(success_results)
    avg_rtf = sum(r['rtf']
                      for r in success_results) / len(success_results)

    print("\n" + "="*20)
    print("并发测试统计报告")
    print("="*20)

    print(f"成功率: {len(success_results)}/{args.total_req}")

    print(f"总运行时间: {end_bench-start_bench:.2f}s")

    print("\n首包时延统计(ms)")

    print(f"平均首包时延: {avg_first_fix:.0f}")
    print(f"P50: {percentile(first_fix_list,50):.0f}")
    print(f"P70: {percentile(first_fix_list,70):.0f}")
    print(f"P80: {percentile(first_fix_list,80):.0f}")
    print(f"P90: {percentile(first_fix_list,90):.0f}")
    print(f"P99: {percentile(first_fix_list,99):.0f}")

    print("\nRTF统计")

    print(f"平均RTF: {avg_rtf:.2f}")
    print(f"P50: {percentile(rtf_list,50):.2f}")
    print(f"P70: {percentile(rtf_list,70):.2f}")
    print(f"P80: {percentile(rtf_list,80):.2f}")
    print(f"P90: {percentile(rtf_list,90):.2f}")
    print(f"P99: {percentile(rtf_list,99):.2f}")

    print(f"\n系统吞吐量(audio_sec / wall_sec): {throughput:.2f}x")

    print("="*20)


if __name__ == "__main__":
    main()