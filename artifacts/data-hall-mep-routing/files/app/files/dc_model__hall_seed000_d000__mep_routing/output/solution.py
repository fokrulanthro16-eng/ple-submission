import ifcopenshell
import ifcopenshell.api
import sys
import json
import numpy as np

def create_model(filename):
    with open('output/reconciliation.json', 'r') as f:
        data = json.load(f)

    model = ifcopenshell.api.run("project.create_file", version="IFC4")
    project = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcProject", name="DataHallProject")
    site = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcSite", name="DataHallSite")
    building = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcBuilding", name="DataHallBuilding")
    storey = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcBuildingStorey", name="GroundFloor")
    
    ifcopenshell.api.run("aggregate.assign_object", model, relating_object=project, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", model, relating_object=site, products=[building])
    ifcopenshell.api.run("aggregate.assign_object", model, relating_object=building, products=[storey])
    
    for row in range(data['cabinet_rows']):
        for col in range(data['cabinets_per_row']):
            rack_name = f"Rack_R{row+1}_C{col+1}"
            rack = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcFurniture", name=rack_name)
            ifcopenshell.api.run("attribute.edit_attributes", model, product=rack, attributes={"ObjectType": "Rack"})
            
            pset = ifcopenshell.api.run("pset.add_pset", model, product=rack, name="Pset_DCM_Rack")
            ifcopenshell.api.run("pset.edit_pset", model, pset=pset, properties={"CabinetID": rack_name})
            
            x = col * 800
            y = row * 2500
            matrix = np.eye(4)
            matrix[0, 3] = x
            matrix[1, 3] = y
            matrix[2, 3] = 0
            ifcopenshell.api.run("geometry.edit_object_placement", model, product=rack, matrix=matrix)
            ifcopenshell.api.run("aggregate.assign_object", model, relating_object=storey, products=[rack])
            
    for row in range(data['cabinet_rows']):
        tray_name = f"Tray_Row_{row+1}"
        tray = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcCableSegment", name=tray_name)
        ifcopenshell.api.run("attribute.edit_attributes", model, product=tray, attributes={"ObjectType": "CableTray"})
        pset = ifcopenshell.api.run("pset.add_pset", model, product=tray, name="Pset_DCM_CableTray")
        ifcopenshell.api.run("pset.edit_pset", model, pset=pset, properties={"Elevation": 3000.0, "Row": row+1})
        ifcopenshell.api.run("aggregate.assign_object", model, relating_object=storey, products=[tray])
    
    model.write(filename)
    print(f"Model saved to {filename}")

if __name__ == "__main__":
    create_model(sys.argv[1] if len(sys.argv) > 1 else "output/model.ifc")
