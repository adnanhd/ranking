f = open('output')
lines = f.readlines()
f.close()

questions = []
answers = []
sources = []

for line in lines:
    if line.startswith('Question:'):
        questions.append(line[10:-1])
    elif line.startswith('Answer'):
        answers.append(line[8:-1])
    elif line.startswith('Source'):
        sources.append(line[8:-1])

f = open('input','w')
lines = []
while questions:
    lines.append(str({'question':questions.pop(0), 'answer':answers.pop(0), 'source':sources.pop(0)}) + '\n')

f.writelines(lines)

f.close()

