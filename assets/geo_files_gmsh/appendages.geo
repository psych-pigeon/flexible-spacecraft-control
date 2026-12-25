SetFactory("OpenCASCADE");
Merge "appendages.step";
//+
Physical Surface("mount_bus", 25) = {12, 8, 4};
Physical Volume("flexible_appendages") = Volume{:};
//+
Physical Surface("mount_bus", 25) += {16};
Mesh.MeshSizeMax = 2;