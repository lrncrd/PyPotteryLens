"""Is a vessel card upright, on its side or upside down? A 4-way rotation model (0/90/180/270)
trained without hand labels: cards from pages printed upright are taken as upright and turned at random.
    orient_rotnet.py build   LIBRARY_DIR ORIENT_JSON OUT_DIR     -> OUT_DIR/cards.csv (all cards, with split)
    orient_rotnet.py train   LIBRARY_DIR OUT_DIR [EPOCHS]         -> OUT_DIR/rotnet.pt, OUT_DIR/train.log
    orient_rotnet.py predict LIBRARY_DIR OUT_DIR                  -> OUT_DIR/pred.csv (scores of the card as it is)
    orient_rotnet.py tta     LIBRARY_DIR OUT_DIR                  -> OUT_DIR/pred_tta.csv (the card judged in its 4 rotations)
    orient_rotnet.py auto    LIBRARY_DIR OUT_DIR [--write]        -> OUT_DIR/orient_auto.csv (+ rotated copies with --write)
Training cards: on a page whose text MinerU reads as upright (p >= 0.8), not flagged as not pottery or
merged, at least 48 px a side. Split by PDF (10 % of PDFs held out). No card image is changed.
"""
import csv, json, os, random, sys, time, hashlib
from pathlib import Path

CMD, L = sys.argv[1], Path(sys.argv[2])
SIZE = 224


def square(im, size=SIZE):
    """the card on a white square, aspect kept (a vessel on its side changes shape, not the frame)"""
    from PIL import Image
    im = im.convert('L'); w, h = im.size; s = max(w, h)
    bg = Image.new('L', (s, s), 255); bg.paste(im, ((s - w) // 2, (s - h) // 2))
    return bg.resize((size, size), Image.BILINEAR)


def model(pretrained=True):
    import torch, torchvision
    m = torchvision.models.efficientnet_b0()
    if pretrained:
        m.load_state_dict(torch.load(Path.home() / '.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth'))
    m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, 4)
    return m


if CMD == 'build':
    orient, OUT = json.load(open(sys.argv[3])), Path(sys.argv[4]); OUT.mkdir(parents=True, exist_ok=True)
    bad = set()
    with open(L / 'schede_vasi.csv', newline='') as f:
        for r in csv.DictReader(f):
            if r['not_pottery'] == '1' or r['merged'] == '1': bad.add((r['project'], r['page_id'], r['vessel_id']))
    n = {'all': 0, 'train_ok': 0}
    with open(L / 'vessels.csv', newline='') as f, open(OUT / 'cards.csv', 'w', newline='') as g:
        w = csv.writer(g); w.writerow(['card', 'pdf', 'pdf_page', 'page_rot', 'page_p', 'use', 'split'])
        for r in csv.DictReader(f):
            card = Path(r['project']) / 'cards' / r['card']
            if not r['card'] or not (L / 'projects' / card).is_file(): continue   # empty name -> the cards/ dir itself
            p = orient.get(r['pdf'], {}).get(str(int(r['pdf_page']) - 1))
            k = max(range(4), key=lambda i: p[i]) if p else -1
            small = (int(r['x1']) - int(r['x0']) < 48) or (int(r['y1']) - int(r['y0']) < 48)
            use = int(k == 0 and p[0] >= 0.8 and r['doubt'] == '' and not small
                      and (r['project'], r['page'], r['id']) not in bad)
            split = 'val' if int(hashlib.md5(r['pdf'].encode()).hexdigest(), 16) % 10 == 0 else 'train'
            w.writerow([card, r['pdf'], r['pdf_page'], k, round(max(p), 3) if p else '', use, split])
            n['all'] += 1; n['train_ok'] += use
    print(n)

elif CMD == 'train':
    import torch, torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    OUT = Path(sys.argv[3]); EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    rows = [r for r in csv.DictReader(open(OUT / 'cards.csv')) if r['use'] == '1']
    tr = [r['card'] for r in rows if r['split'] == 'train']; va = [r['card'] for r in rows if r['split'] == 'val']
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    aug = transforms.Compose([transforms.RandomResizedCrop(SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
                              transforms.ColorJitter(0.3, 0.3)])

    class D(Dataset):
        def __init__(s, cards, train): s.c, s.t = cards, train
        def __len__(s): return len(s.c)
        def __getitem__(s, i):
            from PIL import Image
            im = square(Image.open(L / 'projects' / s.c[i]))
            if s.t: im = aug(im)
            # mirror at random too: the section may be on either side, the rotation is what is learnt
            if s.t and random.random() < .5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
            k = random.randrange(4) if s.t else i % 4
            im = im.rotate(90 * k, expand=False, fillcolor=255)   # counter-clockwise by 90*k
            x = transforms.functional.to_tensor(im).repeat(3, 1, 1)
            return norm(x), k

    dev = torch.device('cuda'); m = model().to(dev)
    dl = DataLoader(D(tr, True), batch_size=128, shuffle=True, num_workers=12, pin_memory=True, drop_last=True,
                    persistent_workers=True)
    dv = DataLoader(D(va, False), batch_size=256, num_workers=12, pin_memory=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(); lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    log = open(OUT / 'train.log', 'a')
    say = lambda *a: (print(*a, flush=True), print(*a, file=log, flush=True))
    say(time.strftime('%F %T'), 'train', len(tr), 'val', len(va), 'epochs', EPOCHS)
    best = 0
    for ep in range(EPOCHS):
        m.train(); t0 = time.time(); tl = 0
        for j, (x, y) in enumerate(dl):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16): loss = lossf(m(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
            if j % 200 == 0: say(time.strftime('%F %T'), f'ep {ep} step {j}/{len(dl)} loss {tl / (j + 1):.4f}')
        m.eval(); C = torch.zeros(4, 4, dtype=torch.long)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x, y in dv:
                p = m(x.to(dev)).argmax(1).cpu()
                for a, b in zip(y, p): C[a, b] += 1
        acc = (C.diag().sum() / C.sum()).item()
        say(time.strftime('%F %T'), f'ep {ep} val acc {acc:.4f} ({time.time() - t0:.0f}s) confusion rows=true 0/90/180/270:', C.tolist())
        if acc > best: best = acc; torch.save(m.state_dict(), OUT / 'rotnet.pt')
    say('TRAIN DONE best val acc', round(best, 4))

elif CMD == 'predict':
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    OUT = Path(sys.argv[3])
    rows = list(csv.DictReader(open(OUT / 'cards.csv')))
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    class D(Dataset):
        def __len__(s): return len(rows)
        def __getitem__(s, i):
            from PIL import Image
            x = transforms.functional.to_tensor(square(Image.open(L / 'projects' / rows[i]['card']))).repeat(3, 1, 1)
            return norm(x), i

    dev = torch.device('cuda'); m = model(False); m.load_state_dict(torch.load(OUT / 'rotnet.pt', map_location=dev)); m.to(dev).eval()
    with open(OUT / 'pred.csv', 'w', newline='') as g:
        w = csv.writer(g); w.writerow(['card', 'pdf', 'pdf_page', 'page_rot', 'use', 'split', 'rot', 'p0', 'p90', 'p180', 'p270'])
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x, idx in DataLoader(D(), batch_size=256, num_workers=12, pin_memory=True):
                pr = torch.softmax(m(x.to(dev)).float(), 1).cpu()
                for i, p in zip(idx.tolist(), pr.tolist()):
                    r = rows[i]; k = max(range(4), key=lambda j: p[j])
                    w.writerow([r['card'], r['pdf'], r['pdf_page'], r['page_rot'], r['use'], r['split'], 90 * k] + [round(v, 4) for v in p])
    print('PREDICT DONE', len(rows))

elif CMD == 'tta':
    # The card is shown in its 4 rotations; view t of a card whose true rotation is r looks rotated by r+t, so
    # q[r] = mean_t p_t[(r+t) % 4]. `agree` = how many of the 4 views point to the same r (4 = fully consistent).
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    OUT = Path(sys.argv[3])
    rows = list(csv.DictReader(open(OUT / 'cards.csv')))
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    class D(Dataset):
        def __len__(s): return len(rows)
        def __getitem__(s, i):
            from PIL import Image
            im = square(Image.open(L / 'projects' / rows[i]['card']))
            xs = [norm(transforms.functional.to_tensor(im.rotate(90 * t, fillcolor=255)).repeat(3, 1, 1)) for t in range(4)]
            return torch.stack(xs), i

    dev = torch.device('cuda'); m = model(False); m.load_state_dict(torch.load(OUT / 'rotnet.pt', map_location=dev)); m.to(dev).eval()
    with open(OUT / 'pred_tta.csv', 'w', newline='') as g:
        w = csv.writer(g); w.writerow(['card', 'pdf', 'pdf_page', 'page_rot', 'use', 'split', 'rot', 'q0', 'q90', 'q180', 'q270', 'agree'])
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x, idx in DataLoader(D(), batch_size=64, num_workers=12, pin_memory=True):
                b = x.shape[0]
                pr = torch.softmax(m(x.view(-1, *x.shape[2:]).to(dev)).float(), 1).view(b, 4, 4).cpu()
                for i, P in zip(idx.tolist(), pr.tolist()):
                    q = [sum(P[t][(r + t) % 4] for t in range(4)) / 4 for r in range(4)]
                    votes = [(max(range(4), key=lambda j: P[t][j]) - t) % 4 for t in range(4)]
                    k = max(range(4), key=lambda j: q[j])
                    rr = rows[i]
                    w.writerow([rr['card'], rr['pdf'], rr['pdf_page'], rr['page_rot'], rr['use'], rr['split'], 90 * k]
                               + [round(v, 4) for v in q] + [votes.count(k)])
    print('TTA DONE', len(rows))

elif CMD == 'auto':
    # Decide, with no eye check, which cards to turn by 90 or 270 degrees. 180 is never applied (house rule:
    # no automatic vertical flip). A card is turned when q >= Q_TURN, >= 3 of its 4 views agree, AND more than half
    # of the cards on its page get the same rotation with q >= Q_MATE: a plate printed sideways turns all its
    # drawings together, while a lone "sideways" card on an upright page was, when looked at, a fragment, a stone
    # or a photo. Measured 2026-12-13: a first rule without the page majority (q >= 0.9, 4/4 views) turned 2,736
    # cards, 18 of them on held-out upright-text pages; 11 of those 18 were plates really printed sideways (pages
    # looked at), the rest ambiguous fragments and non-pottery. With the page majority the held-out turns are
    # exactly those two sideways plates, and 60 random turned cards looked at after the turn were all upright
    # vessels or non-pottery cards (arrows, blanks), no vessel turned the wrong way.
    # The held-out count printed below is still reported: split=val, use=1 are pages whose text is upright.
    from collections import defaultdict, Counter
    OUT = Path(sys.argv[3]); WRITE = '--write' in sys.argv
    Q_TURN, Q_MATE = 0.80, 0.70
    rows = list(csv.DictReader(open(OUT / 'pred_tta.csv')))
    for r in rows:
        r['k'] = int(r['rot']) // 90; r['q'] = float(r['q' + r['rot']]); r['agree'] = int(r['agree'])
    page = defaultdict(list)
    for r in rows:
        page[(r['pdf'], r['pdf_page'])].append(r)

    def decide(r):
        if r['k'] == 0:
            return 0, 'upright'
        if r['k'] == 2:
            return 0, 'upside-down: left as is (no automatic vertical flip)'
        mates = page[(r['pdf'], r['pdf_page'])]
        same = sum(1 for x in mates if x['k'] == r['k'] and x['q'] >= Q_MATE)
        if r['q'] >= Q_TURN and r['agree'] >= 3 and same / len(mates) > 0.5:
            return r['k'], 'page turned'
        return 0, 'side, not sure: left as is'

    out, why = [], Counter()
    for r in rows:
        k, reason = decide(r); r['turn'] = 90 * k; r['reason'] = reason; why[reason] += 1
    val = [r for r in rows if r['split'] == 'val' and r['use'] == '1']
    fp = [r for r in val if r['turn']]
    turned = [r for r in rows if r['turn']]
    upright_pool = sum(1 for r in rows if r['k'] == 0) + len(turned)
    rate = len(fp) / max(1, len(val))
    print('decisions:', dict(why))
    print(f'held-out upright-text cards: {len(val)}, the rule turns {len(fp)} of them ({rate:.3%}), on pages',
          dict(Counter((r['pdf'][:30], r['pdf_page']) for r in fp)))
    print(f'turned in the library: {len(turned)}. Upper bound on wrong turns if every held-out turn were wrong: '
          f'~{rate * upright_pool:.0f}; look at the held-out pages above before trusting that bound '
          f'(on 2026-12-13 both were plates really printed sideways, so the real held-out error was 0).')
    with open(OUT / 'orient_auto.csv', 'w', newline='') as g:
        w = csv.writer(g); w.writerow(['card', 'pdf', 'pdf_page', 'pred_rot', 'q', 'agree', 'turn_ccw', 'reason', 'oriented_card'])
        for r in rows:
            dst = ''
            if r['turn'] and WRITE:
                from PIL import Image
                dst = Path('oriented') / r['card']
                (OUT / dst).parent.mkdir(parents=True, exist_ok=True)
                # the card is rotated by turn degrees counter-clockwise; undo it by turning it back clockwise
                Image.open(L / 'projects' / r['card']).rotate(-r['turn'], expand=True, fillcolor=255).save(OUT / dst)
            w.writerow([r['card'], r['pdf'], r['pdf_page'], r['rot'], round(r['q'], 4), r['agree'], r['turn'], r['reason'], dst])
    print('AUTO DONE', 'copies written' if WRITE else 'no copies (add --write)')
