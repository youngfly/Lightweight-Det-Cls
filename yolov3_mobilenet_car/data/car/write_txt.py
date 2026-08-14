import os
#key_name = ["train","validation"]
key_name = ["test"]
#filename = "train.txt"
filename = "valid.txt"
with open(filename, "w") as train_record:
	for name in key_name:
		images_list_path = os.path.join("images",name)
		images_list = os.listdir(images_list_path)
		head_name = "data/car/images/" + name
		for item in images_list:
			images_name = head_name + "/" + item
			train_record.write(images_name)
			train_record.write("\n")
#记得把最后一行"\n"在txt文档中删除
		
