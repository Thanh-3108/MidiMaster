cmake_minimum_required(VERSION 3.22)
project(MidiMaster VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (MSVC)
    add_compile_options(/utf-8)
endif()

# Locate JUCE 8.0.18-security:
# 1. Explicit -DJUCE_DIR=D:/JUCE
# 2. Local D:/JUCE if present
# 3. FetchContent fallback into <build_dir>/_deps (e.g., D:\MidiMaster_Build\_deps)
set(JUCE_DIR "" CACHE PATH "Path to local JUCE 8.0.x checkout")

if (JUCE_DIR AND EXISTS "${JUCE_DIR}/CMakeLists.txt")
    message(STATUS "Using JUCE from JUCE_DIR: ${JUCE_DIR}")
    add_subdirectory("${JUCE_DIR}" "${CMAKE_BINARY_DIR}/_deps/juce-build" EXCLUDE_FROM_ALL)
elseif (EXISTS "D:/JUCE/CMakeLists.txt" AND NOT FETCHCONTENT_SOURCE_DIR_JUCE)
    message(STATUS "Using local JUCE at D:/JUCE")
    add_subdirectory("D:/JUCE" "${CMAKE_BINARY_DIR}/_deps/juce-build" EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    FetchContent_Declare(
        JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG 8.0.18-security
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(JUCE)
endif()

# ---------------------------------------------------------------------------
# Plugin Target: MidiMasterVST3
# Note: JUCE 8 uses NEEDS_MIDI_OUTPUT (not PRODUCES_MIDI_OUT) and requires a
# 4-character PLUGIN_MANUFACTURER_CODE (Mmst).
# ---------------------------------------------------------------------------
juce_add_plugin(MidiMasterVST3
    PRODUCT_NAME "MidiMaster"
    COMPANY_NAME "MidiMaster"
    BUNDLE_ID "com.midimaster.vst3"
    PLUGIN_MANUFACTURER_CODE Mmst
    PLUGIN_CODE MmV3
    FORMATS VST3 Standalone
    IS_SYNTH TRUE
    NEEDS_MIDI_INPUT TRUE
    NEEDS_MIDI_OUTPUT TRUE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    VST3_CATEGORIES Instrument Synth
    VST3_COPY_DIR "$ENV{LOCALAPPDATA}/Programs/Common/VST3"
    COPY_PLUGIN_AFTER_BUILD TRUE
)

# ---------------------------------------------------------------------------
# Bundled General MIDI SoundFont (GeneralUser GS v1.471, License v2.0)
# Kept as a runtime asset instead of BinaryData so the 32 MB bank does not bloat
# every target's object file. The processor searches the plugin bundle, the
# standalone folder, plugin/assets, and MIDIMASTER_GM_SF2.
# ---------------------------------------------------------------------------
set(MIDIMASTER_GM_SF2 "${CMAKE_CURRENT_SOURCE_DIR}/assets/GeneralUser-GS.sf2")
set(MIDIMASTER_GM_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/assets/GeneralUser-GS-LICENSE.txt")

# JUCE's bundled manifest helper currently emits trailing commas. Normalize the
# JSON after the VST3 bundle and the user-level Cubase scan copy are produced,
# and install the GM SoundFont resources into both bundles.
add_custom_command(TARGET MidiMasterVST3_VST3 POST_BUILD
    COMMAND ${CMAKE_COMMAND}
        "-DMIDIMASTER_VST3_BUNDLE=${CMAKE_BINARY_DIR}/MidiMasterVST3_artefacts/$<CONFIG>/VST3/MidiMaster.vst3"
        "-DMIDIMASTER_VST3_USER_COPY=$ENV{LOCALAPPDATA}/Programs/Common/VST3/MidiMaster.vst3"
        "-DMIDIMASTER_GM_SF2=${MIDIMASTER_GM_SF2}"
        "-DMIDIMASTER_GM_LICENSE=${MIDIMASTER_GM_LICENSE}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/NormalizeVST3Manifest.cmake"
    VERBATIM
)

add_custom_command(TARGET MidiMasterVST3_Standalone POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:MidiMasterVST3_Standalone>/assets"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MIDIMASTER_GM_SF2}"
            "$<TARGET_FILE_DIR:MidiMasterVST3_Standalone>/assets/GeneralUser-GS.sf2"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MIDIMASTER_GM_LICENSE}"
            "$<TARGET_FILE_DIR:MidiMasterVST3_Standalone>/assets/GeneralUser-GS-LICENSE.txt"
    VERBATIM
)

juce_add_binary_data(MidiMasterAssets
    SOURCES
        assets/MidiMasterPreview.sf2
)

target_sources(MidiMasterVST3
    PRIVATE
        Source/Plugin/PluginProcessor.cpp
        Source/Plugin/PluginProcessor.h
        Source/Plugin/PluginEditor.cpp
        Source/Plugin/PluginEditor.h
        Source/Core/ArrangementModel.cpp
        Source/Core/ArrangementModel.h
        Source/Core/ChordUtils.cpp
        Source/Core/ChordUtils.h
        Source/Core/InstrumentCatalog.cpp
        Source/Core/InstrumentCatalog.h
)

target_include_directories(MidiMasterVST3
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/Source"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
)

target_compile_definitions(MidiMasterVST3
    PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
)

target_link_libraries(MidiMasterVST3
    PRIVATE
        MidiMasterAssets
        juce::juce_audio_utils
        juce::juce_audio_processors
        juce::juce_dsp
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# ---------------------------------------------------------------------------
# Headless VST3 Host Verification Executable: Vst3HostTest
# ---------------------------------------------------------------------------
juce_add_console_app(Vst3HostTest
    PRODUCT_NAME "Vst3HostTest"
)

target_sources(Vst3HostTest
    PRIVATE
        tests/Vst3HostTest.cpp
        Source/Plugin/PluginProcessor.cpp
        Source/Plugin/PluginProcessor.h
        Source/Plugin/PluginEditor.cpp
        Source/Plugin/PluginEditor.h
        Source/Core/ArrangementModel.cpp
        Source/Core/ArrangementModel.h
        Source/Core/ChordUtils.cpp
        Source/Core/ChordUtils.h
        Source/Core/InstrumentCatalog.cpp
        Source/Core/InstrumentCatalog.h
)

target_include_directories(Vst3HostTest
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/Source"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
)

target_compile_definitions(Vst3HostTest
    PRIVATE
        JUCE_PLUGINHOST_VST3=1
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        "JucePlugin_Name=\"MidiMaster\""
)

target_link_libraries(Vst3HostTest
    PRIVATE
        MidiMasterAssets
        juce::juce_audio_processors
        juce::juce_audio_utils
        juce::juce_audio_basics
        juce::juce_core
        juce::juce_events
        juce::juce_gui_basics
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags
)

# ---------------------------------------------------------------------------
# Headless Editor UI Probe: MidiMasterUIProbe
#
# A hosted VST3 editor is wrapped in juce::VST3PluginWindow, which paints only
# black and embeds the plugin's native HWND. Offscreen screenshots must
# therefore instantiate the processor/editor directly instead of going through
# the VST3 host wrapper.
# ---------------------------------------------------------------------------
juce_add_console_app(MidiMasterUIProbe
    PRODUCT_NAME "MidiMasterUIProbe"
)

target_sources(MidiMasterUIProbe
    PRIVATE
        tests/EditorUiProbe.cpp
        Source/Plugin/PluginProcessor.cpp
        Source/Plugin/PluginEditor.cpp
        Source/Core/ArrangementModel.cpp
        Source/Core/ChordUtils.cpp
        Source/Core/InstrumentCatalog.cpp
)

target_include_directories(MidiMasterUIProbe
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/Source"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
)

target_compile_definitions(MidiMasterUIProbe
    PRIVATE
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        "JucePlugin_Name=\"MidiMaster\""
)

target_link_libraries(MidiMasterUIProbe
    PRIVATE
        MidiMasterAssets
        juce::juce_audio_utils
        juce::juce_audio_processors
        juce::juce_dsp
        juce::juce_gui_basics
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags
)

# Probe executables are declared above, so their GM bank copy hooks go last.
foreach(midimaster_probe_target Vst3HostTest MidiMasterUIProbe)
    if(TARGET ${midimaster_probe_target})
        add_custom_command(TARGET ${midimaster_probe_target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${midimaster_probe_target}>/assets"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MIDIMASTER_GM_SF2}"
                    "$<TARGET_FILE_DIR:${midimaster_probe_target}>/assets/GeneralUser-GS.sf2"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MIDIMASTER_GM_LICENSE}"
                    "$<TARGET_FILE_DIR:${midimaster_probe_target}>/assets/GeneralUser-GS-LICENSE.txt"
            VERBATIM
        )
    endif()
endforeach()
