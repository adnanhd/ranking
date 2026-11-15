f = open('tale-of-two-cities.txt')

lines = f.readlines()

f.close()

splits = ['I.','II.','III.','IV.','V.','VI.','VII.','VIII.','IX.','X.']
pagedc = []

for line in lines:
    for split in splits:
        if line.startswith(split):
            pagedc.extend([lines.index(line)-3,lines.index(line)+2])

secs = pagedc[1:-1]

i = 1
while len(secs):
    start = secs.pop(0)
    end = secs.pop(0)
    f = open('tale-of-two-cities.' + str(i) + '.txt','w')
    f.writelines(lines[start:end])
    f.close()
    i += 1