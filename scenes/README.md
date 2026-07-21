# Scene runtime architecture

The application runs exactly one object scene per disposable simulation
process. `scene.xml` is the authoring catalog, not the model used directly by
the interactive runtime.

At startup, `tasktol/simulation/loader.py`:

1. keeps the common Franka/workcell/camera definition;
2. keeps only bodies registered for the requested scene;
3. includes only that scene's external object library;
4. removes unused mesh, material, and texture declarations from a shared
   library file;
5. compiles the resulting temporary XML and deletes the XML immediately.

Selecting another scene makes the worker return the requested name. `main.py`
then terminates that worker and launches a fresh one, ensuring the operating
system releases the previous MuJoCo model and OpenGL resources.

## Adding a scene

1. Put reusable object files under `assets/objects/<collection>/`.
2. Add the scene name and its `_ObjectState` entries in `tasktol/simulation/scenes.py`.
3. If objects come from an included XML collection, add its include path to
   `_SCENE_INCLUDES` in `tasktol/simulation/loader.py`.
4. Add the source bodies/include to `scene.xml`.
5. Run:

   ```powershell
   .\.venv\Scripts\python.exe -m tests.test_scene_isolation
   ```

No inactive scene model is cached in RAM or VRAM.
