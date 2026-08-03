from roboflow import Roboflow

# Substitua pela sua API Key (obtida em Settings -> Workspace Settings -> Private API Key no Roboflow)
rf = Roboflow(api_key="lhcpNwDwoSRkRGbsKJ4b")

project = rf.workspace("felipe-gomes-j0qef").project("rumo-ao-champs")
version = project.version(1)
dataset = version.download("yolov8")