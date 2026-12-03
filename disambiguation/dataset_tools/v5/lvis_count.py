import json, sys, collections
W = sys.argv[1]
want = ['key','wallet','pencil','can','beer_can','bottle','beer_bottle','water_bottle','wine_bottle','book','hardback_book','paperback_book','cellular_telephone','fork','spoon','soupspoon','wooden_spoon','apple','orange_(fruit)','pen','remote_control','aerosol_can','sponge','knife','mug','handbag','soda_can','tin_can','flashlight','lipstick','marker','crayon','calculator','key_ring','keychain','purse','notebook','phonebook','sugar_bowl','bath_sponge','tablet_computer','teaspoon','tablespoon','canteen','thermos_bottle']
for split in ['train','val']:
    d = json.load(open(f'{W}/raw/lvis/lvis_v1_{split}.json'))
    cats = {c['id']: c for c in d['categories']}
    byname = {c['name']: c for c in d['categories']}
    if split=='train':
        for n in want:
            if n in byname: c=byname[n]; print(f"{n:22s} id={c['id']:5d} freq={c['frequency']} imgs={c['image_count']} inst={c['instance_count']}  syn={c['synonyms'][:3]}")
            else: print(n, 'MISSING')
    imgs = {i['id']: i for i in d['images']}
    ids = {byname[n]['id'] for n in want if n in byname}
    per = collections.Counter(); neg = collections.Counter(); nonex = collections.Counter()
    seen = collections.defaultdict(set)
    for a in d['annotations']:
        if a['category_id'] in ids: seen[a['category_id']].add(a['image_id'])
    for i in d['images']:
        for c in i.get('neg_category_ids', []):
            if c in ids: neg[c]+=1
        for c in i.get('not_exhaustive_category_ids', []):
            if c in ids: nonex[c]+=1
    print(split, len(imgs))
    for c in sorted(ids, key=lambda c: cats[c]['name']):
        print(f"  {cats[c]['name']:22s} pos_imgs={len(seen[c]):5d} neg_imgs={neg[c]:6d} not_exh={nonex[c]}")
