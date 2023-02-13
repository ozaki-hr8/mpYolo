import os
import codecs

input_folder_path = 'origin'
output_folder_path = 'convert'

for filename in sorted(os.listdir(input_folder_path)):
    input_file_path = os.path.join(input_folder_path, filename)
    output_file_path = os.path.join(output_folder_path, filename)
    with codecs.open(input_file_path, 'r', 'utf-8', 'ignore') as f:
        lines = f.readlines()
    with open(output_file_path, 'w') as f:
        for line in lines:
            columns = line.strip().split(' ')
            columns[0] = '39' #対象クラスの番号
            f.write(' '.join(columns))