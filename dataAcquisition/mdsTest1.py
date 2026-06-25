import mdsthin
conn = mdsthin.Connection('atlas.gat.com')
conn.openTree('efit01', 180000)

for path in paths:
    try:
        print(path)
        data = conn.get(path)
        print(data)
        print()
    except Exception as e:
        print(path)
        print(e)
        print('FAILED!')

