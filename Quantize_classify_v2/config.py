from flask import Flask
app = Flask(__name__)


dest_url = 'http://192.168.20.66:8080/add_model'

add_task_url = 'http://192.168.30.13:12885/lighten/add_task'
update_task_url = 'http://192.168.30.13:12885/lighten/update_task'
query_task_url = 'http://192.168.30.13:12885/lighten/get_taskinfo_by_taskid'

SERVICE_PORT = '12482'
