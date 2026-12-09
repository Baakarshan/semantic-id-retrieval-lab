#!/usr/bin/env python3
"""One-shot dashboard. All progress comes from durable experiment receipts."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

PROJECT = Path('/root/learning/cf-exposure')
RUNS = [('sft-balanced', 42), ('sft-rqvae', 42)] + [(arm, seed) for arm in ('rule','raw','centered','std') for seed in (42,43,44)]


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def bar(done, total):
    n = min(18,max(0,int(18*done/max(total,1))))
    return '█'*n+'░'*(18-n)


def progress(name, done, total, unit='', info=''):
    print(f'  {name:<18} {bar(done,total)}  {done:,}/{total:,} {unit}  {info}')


def cpu():
    line = list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(line),sum(line[3:5])


def hardware():
    a=cpu()
    query='index,utilization.gpu,memory.used,memory.total,power.draw'
    result=subprocess.run(['nvidia-smi','--query-gpu='+query,'--format=csv,noheader,nounits'],capture_output=True,text=True)
    time.sleep(.35)
    b=cpu()
    busy=100*(1-(b[1]-a[1])/max(1,b[0]-a[0]))
    mem={k:int(v.split()[0]) for k,v in (r.split(':') for r in Path('/proc/meminfo').read_text().splitlines())}
    print(f'  CPU {busy:5.1f}% · {len(os.sched_getaffinity(0))} 个可用核     可用内存 {mem["MemAvailable"]/1048576:.1f}/{mem["MemTotal"]/1048576:.1f} GiB · 文件缓存 {mem["Cached"]/1048576:.1f} GiB')
    usage=read('work/cf/telemetry.json')
    samples=[s for s in usage.get('samples',[]) if s['t']>=time.time()-300]
    for line in result.stdout.splitlines():
        ix,util,used,total,power=(v.strip() for v in line.split(','))
        avg=[s['gpu'][ix] for s in samples if ix in s.get('gpu',{})]
        window=f' · 近 {min(300,int(time.time()-samples[0]["t"])+1)} 秒均值 {sum(avg)/len(avg):.0f}%' if avg else ''
        print(f'  GPU {ix}  {bar(float(util),100)}  {util:>3}% · 显存 {float(used)/1024:.1f}/{float(total)/1024:.1f} GiB · {power} W{window}')
    for label,path in [('系统盘','/'),('实验盘','/cloud/cloud-ssd1')]:
        d=shutil.disk_usage(path)
        print(f'  {label}  {d.used/2**30:.1f} GiB 已用 · {d.free/2**30:.1f} GiB 可用')


def show():
    os.chdir(PROJECT)
    now=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%m-%d %H:%M:%S')
    queue=read('work/cf/queue.json')
    print(f'项目一 · 协同奖励曝光去偏     {now} 北京时间')
    print('队列',queue.get('status','单卡部署 / 环境准备'),queue.get('message',''))
    if queue.get('total'):
        progress('已完成子任务',len(queue.get('done',[])),queue['total'])
    if queue.get('updated'):
        print(f'  调度心跳 {int(time.time()-queue["updated"])} 秒前')
    hardware()
    print('\n阶段进度')
    data=read('work/data/complete.json')
    progress('5-core 数据',int(bool(data)),1,info=f'{data.get("items",0):,} 商品')
    embeddings=list(Path('work/embedding').glob('progress-*.json'))
    blocks=list(Path('work/embedding').glob('*/*.npz'))
    nitems=data.get('items',1)
    encoded=sum(max(0,min(256,nitems-int(b.stem))) for b in blocks if b.stem.isdigit())
    if Path('work/embedding/catalog.npz').is_file():
        progress('商品向量',data.get('items',1),data.get('items',1),'件')
    elif embeddings or encoded:
        progress('商品向量',min(encoded,nitems),nitems,'件','已写入的唯一商品')
    else: progress('商品向量',0,data.get('items',1),'件')
    quants=['balanced','rqvae','rqkmeans_plus','flash']
    complete=[q for q in quants if Path('work/quant/full',q,'sid.json').is_file()]
    progress('语义码本',len(complete),4,info=', '.join(complete))
    for q in quants:
        rec=read(Path('work/quant/full',q,'progress.json'))
        if rec and q not in complete:
            progress('  '+q,rec.get('done',0),rec.get('total',1),info=rec.get('stage',''))
    g=read('experiments/upstream-gate.json')
    if g:
        checks=g['checks']
        ok=sum(v['passed'] for v in checks.values())
        print(f'  语义门禁 {ok}/{len(checks)} 路通过 · 首层活跃数、前缀数、语义顺序、商品回查')
        for name,row in checks.items():
            if not row['passed']:
                print('    '+name+' 未通过',', '.join(k for k,v in row['checks'].items() if not v))
    acceptance=read('experiments/cf/acceptance.json')
    if acceptance.get('passed'):
        print('  百步校验通过 · 两种子轨迹已比对 · CC =',acceptance['CC'])
    cf=read('work/cf/sasrec-progress.json')
    cf_done=Path('experiments/cf/sasrec.json').is_file()
    progress('SASRec / 奖励统计',cf.get('total',1) if cf_done else cf.get('done',0),cf.get('total',1),info='已完成' if cf_done else cf.get('stage','待运行'))
    for name in ('sft-balanced-42','raw-42','raw-43'):
        p=Path('work/cf/smoke',name)
        r=read(p/'progress.json')
        rate=r.get('updates_per_second')
        detail=f'{rate:.2f} 步/秒' if rate else ''
        progress('冒烟 '+name,100 if (p/'trained.json').exists() else r.get('done',0),100,'步',detail)
    for arm,seed in RUNS:
        name=f'{arm}-{seed}'
        p=Path('work/cf/runs',name)
        r=read(p/'progress.json')
        train=(p/'trained.json').is_file()
        if not r and not train:
            print(f'  {name:<18} 待训练')
            continue
        ev=Path('work/cf-eval',name)
        rows=[read(x) for x in ev.glob('shard-*/progress.json')]
        n=sum(v.get('done',0) for v in rows)
        progress(name,r.get('done',0),r.get('total',1),'步',f'训练{"已完成" if train else "中"} · 评测 {n:,}/{data.get("records",{}).get("test","?")}')
    for active in queue.get('active',[]):
        cards=active.get('cards',[])
        device='GPU '+', '.join(map(str,cards)) if cards else 'CPU'
        print('  执行中',active['id'], '·',device,'· 日志',active.get('log',''))
    if queue.get('active') and all(task['id']=='index-balanced' for task in queue['active']):
        print('  均衡聚类正在 CPU 求解容量约束。下一路码本和训练等待其输出。')
    print('  技术报告', '已生成' if Path('experiments/cf-exposure/summary.json').is_file() else '待生成')
    draws=any(Path('work/cf/bootstrap/draws').glob('*.npy'))
    panels=sum(bool(list((Path('work/cf/bootstrap/panels')/f'{arm}-{seed}').glob('*.npy'))) for arm,seed in RUNS)
    progress('CPU 统计',panels,len(RUNS),'模型', '2,000 轮分组抽样已备妥，按模型评测完成顺序计算' if draws else '等待分组抽样')
    for k in ('error','reason'):
        if queue.get(k): print('  '+k,queue[k])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--remote',action='store_true')
    args=parser.parse_args()
    if args.remote: show()
    else:
        cli=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','recsys-24g','python3 /root/learning/cf-exposure/scripts/cf_monitor.py --remote']
        result=subprocess.run(cli)
        if result.returncode:
            try:
                d=json.loads(subprocess.check_output(['compshare','--json','instance','show','uhost-1yoa1jb06vta'],timeout=20))
                print('云平台实例状态',d['data']['UHostSet'][0]['State'])
            except (OSError,ValueError,KeyError,subprocess.SubprocessError): pass
            raise SystemExit(result.returncode)
