"""Track Anything Studio: Blender add-on. The engine modules beside it run outside Blender."""
try:
    import bpy
except ModuleNotFoundError:    # the engine and its tests run without Blender
    bpy = None

if bpy:
    from . import areas_ui

    class TRACKANYTHING_AP_preferences(bpy.types.AddonPreferences):
        bl_idname = __package__
        root: bpy.props.StringProperty(name="Track Anything Studio folder", subtype="DIR_PATH",
                                       description="Repository folder where scripts/setup.sh was run")

        def draw(self, context):
            self.layout.prop(self, "root")

    class TRACKANYTHING_PT_main(bpy.types.Panel):
        bl_label = "Track Anything"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Track Anything"

        def draw(self, context):
            pass

    def register():
        bpy.utils.register_class(TRACKANYTHING_AP_preferences)
        bpy.utils.register_class(TRACKANYTHING_PT_main)
        areas_ui.register()

    def unregister():
        areas_ui.unregister()
        bpy.utils.unregister_class(TRACKANYTHING_PT_main)
        bpy.utils.unregister_class(TRACKANYTHING_AP_preferences)
