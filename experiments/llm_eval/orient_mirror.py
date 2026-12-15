"""Is the section of a vessel drawing on the left or on the right of its axis? A 2-way model trained without hand
labels, then a per-card decision to mirror. Cards are read AS ORIENTED (orient_auto.csv's turned copies).
    orient_mirror.py train   LIBRARY_DIR ORIENT_DIR [EPOCHS]  -> ORIENT_DIR/mirror.pt, mirror_train.log
    orient_mirror.py predict LIBRARY_DIR ORIENT_DIR           -> ORIENT_DIR/mirror_pred.csv
TRAINING CARDS (features.csv, card_features.py): a vessel with an axis line whose filled ink (black section) is at
least 4x larger on the left than on the right, and >= 8 % of its ink. Looked at on 2026-12-13: those are black
sections on the left, nearly always; the reverse rule (black on the right) is NOT used, because there the black was
mostly painted decoration or shading of the outer surface, with a thin section on the left. Each training card is
shown as it is (label 0 = section left) or mirrored (label 1 = section right), so the classes are balanced and
the model has to find the section, not the dark half. Split by PDF (md5, 10 % held out). Upside-down cards
(rotation 180, left as is by orient_auto) and cards flagged not pottery are left out.
PREDICT: p_right = mean(p(card)[1], p(mirrored card)[0]).
"""
import csv, sys, random, hashlib, time
from pathlib import Path

CMD, L, O = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
SIZE = 224


def square(im, size=SIZE):
    from PIL import Image
    im = im.convert('L'); w, h = im.size; s = max(w, h)
    bg = Image.new('L', (s, s), 255); bg.paste(im, ((s - w) // 2, (s - h) // 2))
    return bg.resize((size, size), Image.BILINEAR)


def model(pretrained=True):
    import torch, torchvision
    m = torchvision.models.efficientnet_b0()
    if pretrained:
        m.load_state_dict(torch.load(Path.home() / '.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth'))
    m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, 2)
    return m


def cards():
    auto = {r['card']: r for r in csv.DictReader(open(O / 'orient_auto.csv'))}
    notp = set()
    for r in csv.DictReader(open(L / 'not_pottery_auto.csv')):
        notp.add(r['card'])
    feats = {r['card']: r for r in csv.DictReader(open(O / 'features.csv'))}
    out = []
    for c, a in auto.items():
        if a['pred_rot'] == '180' or c in notp:
            continue
        f = feats.get(c, {})
        try:
            fl, fr, ax = float(f['fill_l']), float(f['fill_r']), float(f['axis'])
        except (KeyError, ValueError, TypeError):
            fl = fr = 0.0; ax = -1
        train_ok = ax >= 0 and fl + fr >= 0.08 and fl >= 4 * fr
        split = 'val' if int(hashlib.md5(a['pdf'].encode()).hexdigest(), 16) % 10 == 0 else 'train'
        path = O / a['oriented_card'] if a['oriented_card'] else L / 'projects' / c
        out.append(dict(card=c, pdf=a['pdf'], pdf_page=a['pdf_page'], path=str(path), train_ok=train_ok, split=split))
    return out


if CMD == 'train':
    import torch, torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    rows = [r for r in cards() if r['train_ok']]
    tr = [r['path'] for r in rows if r['split'] == 'train']; va = [r['path'] for r in rows if r['split'] == 'val']
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    aug = transforms.Compose([transforms.RandomResizedCrop(SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
                              transforms.ColorJitter(0.3, 0.3)])

    class D(Dataset):
        def __init__(s, paths, train): s.p, s.t = paths, train
        def __len__(s): return len(s.p)
        def __getitem__(s, i):
            from PIL import Image
            im = square(Image.open(s.p[i]))
            if s.t: im = aug(im)
            y = random.randrange(2) if s.t else i % 2
            if y: im = im.transpose(Image.FLIP_LEFT_RIGHT)
            return norm(transforms.functional.to_tensor(im).repeat(3, 1, 1)), y

    dev = torch.device('cuda'); m = model().to(dev)
    dl = DataLoader(D(tr, True), batch_size=128, shuffle=True, num_workers=12, pin_memory=True, drop_last=True, persistent_workers=True)
    dv = DataLoader(D(va, False), batch_size=256, num_workers=12, pin_memory=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(); lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    log = open(O / 'mirror_train.log', 'a')
    say = lambda *a: (print(*a, flush=True), print(*a, file=log, flush=True))
    say(time.strftime('%F %T'), 'train', len(tr), 'val', len(va), 'epochs', EPOCHS)
    best = 0
    for ep in range(EPOCHS):
        m.train()
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16): loss = lossf(m(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        m.eval(); ok = n = 0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x, y in dv:
                ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item(); n += len(y)
        say(time.strftime('%F %T'), f'ep {ep} val acc {ok / n:.4f}')
        if ok / n > best: best = ok / n; torch.save(m.state_dict(), O / 'mirror.pt')
    say('MIRROR TRAIN DONE best val acc', round(best, 4))

elif CMD == 'predict':
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    rows = cards()
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    class D(Dataset):
        def __len__(s): return len(rows)
        def __getitem__(s, i):
            from PIL import Image
            im = square(Image.open(rows[i]['path']))
            a = norm(transforms.functional.to_tensor(im).repeat(3, 1, 1))
            b = norm(transforms.functional.to_tensor(im.transpose(Image.FLIP_LEFT_RIGHT)).repeat(3, 1, 1))
            return torch.stack([a, b]), i

    dev = torch.device('cuda'); m = model(False); m.load_state_dict(torch.load(O / 'mirror.pt', map_location=dev)); m.to(dev).eval()
    with open(O / 'mirror_pred.csv', 'w', newline='') as g:
        w = csv.writer(g); w.writerow(['card', 'pdf', 'pdf_page', 'split', 'train_ok', 'p_right'])
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x, idx in DataLoader(D(), batch_size=128, num_workers=12, pin_memory=True):
                b = x.shape[0]
                p = torch.softmax(m(x.view(-1, *x.shape[2:]).to(dev)).float(), 1).view(b, 2, 2).cpu()
                for i, P in zip(idx.tolist(), p.tolist()):
                    r = rows[i]
                    w.writerow([r['card'], r['pdf'], r['pdf_page'], r['split'], int(r['train_ok']),
                                round((P[0][1] + P[1][0]) / 2, 4)])
    print('MIRROR PREDICT DONE', len(rows))

elif CMD == 'apply':
    # Mirror a card when p_right >= P_MIRROR and the card has an axis line (features.csv), or when most cards of its
    # page (>= 60 %, at least 3) are mirrored too. Looked at on 2026-12-13, 50 random cards of the p >= 0.9 set:
    # ~45 had the section on the right indeed; the misses (decoration on both halves, a thin left section under a
    # painted right half, a tool, near-blank cards) sat mostly between 0.90 and 0.95, hence P_MIRROR = 0.95.
    # Writes orient_final.csv (one row per card: turn, mirror, the card to use) and, with --write, the copies under
    # ORIENT_DIR/oriented/ (turned and/or mirrored). Original cards are never changed.
    from collections import defaultdict
    WRITE = '--write' in sys.argv; P_MIRROR = 0.95
    feats = {r['card']: r for r in csv.DictReader(open(O / 'features.csv'))}
    pred = {r['card']: r for r in csv.DictReader(open(O / 'mirror_pred.csv'))}
    page = defaultdict(list)
    for r in pred.values():
        page[(r['pdf'], r['pdf_page'])].append(float(r['p_right']))

    def has_axis(c):
        try: return float(feats[c]['axis']) >= 0
        except (KeyError, ValueError): return False

    def mirror(c):
        r = pred.get(c)
        if not r or float(r['p_right']) < P_MIRROR: return False
        if has_axis(c): return True
        m = page[(r['pdf'], r['pdf_page'])]
        return len(m) >= 3 and sum(p >= P_MIRROR for p in m) / len(m) >= 0.6

    n = {'turned': 0, 'mirrored': 0, 'both': 0}
    with open(O / 'orient_final.csv', 'w', newline='') as g:
        w = csv.writer(g); w.writerow(['card', 'pdf', 'pdf_page', 'turn_ccw', 'turn_reason', 'p_right', 'mirror', 'use_card'])
        for a in csv.DictReader(open(O / 'orient_auto.csv')):
            c = a['card']; turn = int(a['turn_ccw']); mir = mirror(c)
            use = ''
            if turn or mir:
                use = str(Path('oriented') / c)
                if WRITE and mir:
                    from PIL import Image
                    im = Image.open(L / 'projects' / c)
                    if turn: im = im.rotate(-turn, expand=True, fillcolor=(255, 255, 255) if im.mode == 'RGB' else 255)
                    (O / use).parent.mkdir(parents=True, exist_ok=True)
                    im.transpose(Image.FLIP_LEFT_RIGHT).save(O / use)
                n['both' if turn and mir else 'turned' if turn else 'mirrored'] += 1
            w.writerow([c, a['pdf'], a['pdf_page'], turn, a['reason'], pred[c]['p_right'] if c in pred else '', int(mir), use or c])
    print('APPLY DONE', n, 'copies written' if WRITE else 'no copies (add --write)')
