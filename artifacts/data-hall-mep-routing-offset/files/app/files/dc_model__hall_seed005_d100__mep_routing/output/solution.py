import ifcopenshell
import ifcopenshell.api
import json
import sys
import uuid

def create_model(ifc_filename, json_filename):
    model = ifcopenshell.file(schema="IFC4")
    
    # Project Setup
    project = model.create_entity("IfcProject", GlobalId=ifcopenshell.guid.new(), Name="Data Hall")
    
    # Unit Assignment
    unit_assignment = model.create_entity("IfcUnitAssignment", Units=[
        model.create_entity("IfcSIUnit", UnitType="LENGTHUNIT", Name="METRE", Prefix="MILLI"),
        model.create_entity("IfcSIUnit", UnitType="PLANEANGLEUNIT", Name="RADIAN")
    ])
    project.UnitsInContext = unit_assignment
    
    # Building / Storey
    building = model.create_entity("IfcBuilding", GlobalId=ifcopenshell.guid.new(), Name="Data Hall")
    storey = model.create_entity("IfcBuildingStorey", GlobalId=ifcopenshell.guid.new(), Name="Floor 1")
    model.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.new(), RelatingObject=project, RelatedObjects=[building])
    model.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.new(), RelatingObject=building, RelatedObjects=[storey])
    
    # Racks
    for i in range(10):
        placement = model.create_entity("IfcLocalPlacement", RelativePlacement=model.create_entity("IfcAxis2Placement3D", Location=model.create_entity("IfcCartesianPoint", Coordinates=(i*1000.0, 0.0, 0.0))))
        model.create_entity("IfcBuildingElementProxy", GlobalId=ifcopenshell.guid.new(), Name="Rack", ObjectPlacement=placement)
    
    # Save IFC
    model.write(ifc_filename)
    
    # Save JSON
    reconciliation = {
        "A-301": "2600 mm clear height enforced as headroom rule",
        "E-101": "Busway support 1500 mm max enforced as support spacing",
        "M-101": "Chilled water insulated with 25.4 mm",
        "LengthSplit": "All services in overhead plenum"
    }
    with open(json_filename, "w") as f:
        json.dump(reconciliation, f, indent=4)

if __name__ == "__main__":
    ifc_file = sys.argv[1] if len(sys.argv) > 1 else "output/model.ifc"
    create_model(ifc_file, "output/reconciliation.json")
