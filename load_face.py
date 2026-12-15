import json


with open('attendance.json', 'r') as f:
    attendance_data = json.load(f)
people_data = attendance_data.get('people')
i=0
while(True):
    if people_data[i]['name'] == 'John Doe':
        print(people_data[i]['attendance'])
        print(people_data[i]['photo'])
        break


