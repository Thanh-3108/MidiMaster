/*
    Headless editor probe for MidiMaster.

    The VST3 host path cannot render the editor offscreen: JUCE wraps the plugin
    view in VST3PluginWindow, which paints only black and embeds the plugin's
    native HWND. This probe instantiates MidiMasterAudioProcessor and its real
    editor directly, applies the requested arrangement operations, then renders
    the editor into a software-backed image and reports real layout/model state.
*/

#include <juce_gui_basics/juce_gui_basics.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <set>
#include <vector>

#include "Core/InstrumentCatalog.h"
#include "Plugin/PluginEditor.h"
#include "Plugin/PluginProcessor.h"

namespace
{
bool isBlankImage (const juce::Image& image)
{
    if (! image.isValid())
        return true;

    std::set<juce::uint32> colours;
    const int stepX = juce::jmax (1, image.getWidth() / 64);
    const int stepY = juce::jmax (1, image.getHeight() / 64);
    for (int y = 0; y < image.getHeight(); y += stepY)
        for (int x = 0; x < image.getWidth(); x += stepX)
            colours.insert (image.getPixelAt (x, y).getARGB());

    return colours.size() < 8;
}

juce::Image renderEditorImage (juce::AudioProcessorEditor& editor)
{
    editor.setVisible (true);
    if (editor.getWidth() <= 0 || editor.getHeight() <= 0)
        return {};

    editor.resized();

    juce::Image image (juce::Image::ARGB,
                       editor.getWidth(),
                       editor.getHeight(),
                       true,
                       juce::SoftwareImageType());
    {
        juce::Graphics graphics (image);
        editor.paintEntireComponent (graphics, true);
    }

    if (isBlankImage (image))
        image = editor.createComponentSnapshot (editor.getLocalBounds(),
                                                true,
                                                1.0f,
                                                juce::SoftwareImageType());
    return image;
}

juce::var hexColour (juce::Colour colour)
{
    return "#" + colour.toDisplayString (false).toUpperCase();
}

juce::var zoneObject (juce::Rectangle<int> bounds)
{
    juce::var zone (new juce::DynamicObject());
    auto* object = zone.getDynamicObject();
    object->setProperty ("x", bounds.getX());
    object->setProperty ("y", bounds.getY());
    object->setProperty ("width", bounds.getWidth());
    object->setProperty ("height", bounds.getHeight());
    return zone;
}

juce::var getJson (const juce::String& url, int& status, int timeoutMs = 1500)
{
    auto options = juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inAddress)
                       .withConnectionTimeoutMs (timeoutMs)
                       .withStatusCode (&status);
    auto stream = juce::URL (url).createInputStream (options);
    if (stream == nullptr)
        return {};
    return juce::JSON::parse (stream->readEntireStreamAsString());
}

juce::var postJson (const juce::String& baseUrl, const juce::String& path,
                    const juce::var& payload, int& status, int timeoutMs = 60000)
{
    auto url = juce::URL (baseUrl + path).withPOSTData (juce::JSON::toString (payload));
    auto options = juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inPostData)
                       .withExtraHeaders ("Content-Type: application/json\r\n")
                       .withConnectionTimeoutMs (timeoutMs)
                       .withStatusCode (&status);
    auto stream = url.createInputStream (options);
    if (stream == nullptr)
        return {};
    return juce::JSON::parse (stream->readEntireStreamAsString());
}

void probeSidecar (midimaster::ArrangementModel& model)
{
    int status = 0;
    const auto health = getJson (model.sidecarUrl + "/health", status, 1500);
    const bool ok = status >= 200 && status < 300
                    && health.getProperty ("status", {}).toString() == "ok";
    model.sidecarConnected = ok;
    if (ok)
    {
        auto device = health.getProperty ("device", {}).toString();
        if (device.isEmpty())
            device = "cpu";
        model.sidecarBackend = "Local Sidecar (" + device.toUpperCase() + ")";
        model.sidecarStatusText = "Local Sidecar · " + device.toUpperCase();
    }
    else
    {
        model.sidecarBackend = "offline";
        model.sidecarStatusText = "Sidecar offline";
    }
}

void applySlotStates (midimaster::ArrangementModel& model, const juce::String& text)
{
    auto items = juce::StringArray::fromTokens (text, ",", "");
    for (const auto& item : items)
    {
        const auto trimmed = item.trim();
        const int equals = trimmed.indexOfChar ('=');
        if (equals <= 0)
            continue;
        const int slotIdx = trimmed.substring (0, equals).trim().getIntValue();
        const auto state = trimmed.substring (equals + 1).trim().toUpperCase();
        model.setSlotState (slotIdx, state);
    }
}

bool runGeneration (midimaster::ArrangementModel& model, int targetSlotIdx, bool infill,
                    juce::String& error)
{
    if (! model.sidecarConnected)
    {
        error = "Sidecar offline";
        model.lastError = error;
        return false;
    }

    if (infill)
    {
        const auto* target = model.findSlot (targetSlotIdx);
        if (target == nullptr)
        {
            error = "Invalid target slot";
            model.lastError = error;
            return false;
        }
        if (target->isMuted())
        {
            error = "Cannot regenerate a muted slot";
            model.lastError = error;
            return false;
        }
    }
    else if (! model.getSlots().empty()
             && std::all_of (model.getSlots().begin(), model.getSlots().end(),
                             [] (const auto& slot) { return slot.isMuted(); }))
    {
        error = "All arrangement slots are muted";
        model.lastError = error;
        return false;
    }

    const auto payload = model.buildGeneratePayload (infill, targetSlotIdx, model.presetId());
    int status = 0;
    const auto response = postJson (model.sidecarUrl, "/generate", payload, status, 60000);
    if (status < 200 || status >= 300)
    {
        error = response.getProperty ("detail", {}).toString();
        if (error.isEmpty())
            error = status == 0 ? "Sidecar offline"
                                : "Generation failed (HTTP " + juce::String (status) + ")";
        model.lastError = error;
        return false;
    }

    const auto slots = response.getProperty ("slots", {});
    if (! model.mergeGeneratedSlots (slots, error, infill, targetSlotIdx))
        return false;

    const auto tokensPerSec = static_cast<double> (response.getProperty ("tokens_per_sec", 0.0));
    model.setGenerationStats (tokensPerSec, model.totalNoteCount());
    return true;
}

struct ProbeOptions
{
    juce::String outputPng;
    juce::String sidecarUrl;
    juce::String importMidi;
    juce::String selectPreset;
    juce::String setMode;
    juce::String setBars;
    juce::String setDawSync;
    juce::String hostBpm;
    juce::String hostTimeSig;
    juce::String setMaskSpan;
    juce::String maskSpan;
    juce::String setChords;
    juce::String addSubtrack;
    juce::String filterInstruments;
    juce::String slotStates;
    juce::String toggleState;
    juce::String creativity;
    juce::String density;
    juce::String expression;
    juce::String activeSlot;
    juce::String exportFull;
    juce::String exportMidi;
    juce::String exportActive;
    juce::String regenSlot;
    juce::String showExpressionOverlays;
    bool toggleAudition = false;
    bool autoDetectChords = false;
    bool generate = false;
    bool triggerGenerate = false;
    bool listInstruments = false;
    bool dumpOntology = false;
    bool json = false;
};

juce::var buildReport (MidiMasterAudioProcessorEditor& editor, const juce::Image& image)
{
    auto& model = editor.model();
    juce::var report = model.toJson();
    auto* object = report.getDynamicObject();

    object->setProperty ("width", editor.getWidth());
    object->setProperty ("height", editor.getHeight());
    object->setProperty ("png_width", image.getWidth());
    object->setProperty ("png_height", image.getHeight());

    juce::var zones (new juce::DynamicObject());
    auto* zoneObjectPtr = zones.getDynamicObject();
    zoneObjectPtr->setProperty ("top_header",
                                zoneObject (MidiMasterAudioProcessorEditor::topHeaderBounds()
                                                .withWidth (editor.getWidth())));
    zoneObjectPtr->setProperty ("chord_mask_ruler",
                                zoneObject (MidiMasterAudioProcessorEditor::chordRulerBounds()
                                                .withWidth (editor.getWidth())));
    zoneObjectPtr->setProperty ("arrangement_matrix_and_roll",
                                zoneObject (MidiMasterAudioProcessorEditor::matrixBounds()
                                                .withWidth (editor.getWidth())));
    zoneObjectPtr->setProperty ("bottom_dock",
                                zoneObject (MidiMasterAudioProcessorEditor::bottomDockBounds()
                                                .withWidth (editor.getWidth())));
    object->setProperty ("zones", zones);

    juce::var split (new juce::DynamicObject());
    split.getDynamicObject()->setProperty ("track_header_width", MidiMasterAudioProcessorEditor::trackHeaderWidth());
    split.getDynamicObject()->setProperty ("piano_roll_width", MidiMasterAudioProcessorEditor::pianoRollWidth());
    object->setProperty ("zone3_split", split);

    juce::var colors (new juce::DynamicObject());
    colors.getDynamicObject()->setProperty ("lock", hexColour (MidiMasterAudioProcessorEditor::lockColour()));
    colors.getDynamicObject()->setProperty ("infill", hexColour (MidiMasterAudioProcessorEditor::infillColour()));
    colors.getDynamicObject()->setProperty ("expression", hexColour (MidiMasterAudioProcessorEditor::expressionColour()));
    object->setProperty ("colors", colors);

    if (auto* zone3 = object->getProperty ("zone3").getDynamicObject())
    {
        if (auto* roll = zone3->getProperty ("piano_roll").getDynamicObject())
        {
            roll->setProperty ("rendered_note_rects", editor.getRenderedNoteRectCount());
            roll->setProperty ("rendered_bend_points", editor.getRenderedBendPointCount());
            roll->setProperty ("rendered_sustain_events", editor.getRenderedSustainEventCount());
        }
    }

    return report;
}
} // namespace

int main (int argc, char* argv[])
{
    ProbeOptions options;

    for (int i = 1; i < argc; ++i)
    {
        const juce::String arg (argv[i]);
        auto next = [&] () -> juce::String
        {
            return i + 1 < argc ? juce::String (argv[++i]) : juce::String();
        };

        if (arg == "--json")                          options.json = true;
        else if (arg == "--output-png")               options.outputPng = next();
        else if (arg == "--vst3" || arg == "--case")  next();
        else if (arg == "--sidecar-url")              options.sidecarUrl = next();
        else if (arg == "--import-midi")              options.importMidi = next();
        else if (arg == "--select-preset" || arg == "--preset") options.selectPreset = next();
        else if (arg == "--set-mode" || arg == "--mode")       options.setMode = next();
        else if (arg == "--set-bars" || arg == "--bars")       options.setBars = next();
        else if (arg == "--set-daw-sync" || arg == "--daw-sync") options.setDawSync = next();
        else if (arg == "--host-bpm")                 options.hostBpm = next();
        else if (arg == "--host-timesig")             options.hostTimeSig = next();
        else if (arg == "--set-mask-span")            options.setMaskSpan = next();
        else if (arg == "--mask-span")                options.maskSpan = next();
        else if (arg == "--set-chords")               options.setChords = next();
        else if (arg == "--add-subtrack")             options.addSubtrack = next();
        else if (arg == "--list-instruments")         options.listInstruments = true;
        else if (arg == "--filter-instruments")       options.filterInstruments = next();
        else if (arg == "--slot-states")              options.slotStates = next();
        else if (arg == "--toggle-state")             options.toggleState = next();
        else if (arg == "--set-slot")                 next();
        else if (arg == "--set-inst")                 next();
        else if (arg == "--set-state")                next();
        else if (arg == "--set-channel")              next();
        else if (arg == "--regen-slot")               options.regenSlot = next();
        else if (arg == "--set-creativity" || arg == "--creativity") options.creativity = next();
        else if (arg == "--set-density" || arg == "--density")       options.density = next();
        else if (arg == "--set-expression" || arg == "--expression-depth" || arg == "--expression") options.expression = next();
        else if (arg == "--show-expression-overlays") options.showExpressionOverlays = next();
        else if (arg == "--active-slot")              options.activeSlot = next();
        else if (arg == "--export-full" || arg == "--export-midi") options.exportFull = next();
        else if (arg == "--export-active")            options.exportActive = next();
        else if (arg == "--generate")                 options.generate = true;
        else if (arg == "--trigger-generate")         options.triggerGenerate = true;
        else if (arg == "--toggle-audition")          options.toggleAudition = true;
        else if (arg == "--auto-detect-chords")       options.autoDetectChords = true;
        else if (arg == "--dump-ontology")            options.dumpOntology = true;
    }

    // Slot-scoped operations need an argument sequence, so scan again for the
    // common "--set-slot N --set-state/--set-inst/--set-channel X" pattern.
    struct SlotOp { juce::String kind; juce::String value; int slot = 0; };
    std::vector<SlotOp> slotOps;
    {
        int currentSlot = 0;
        for (int i = 1; i < argc; ++i)
        {
            const juce::String arg (argv[i]);
            if (arg == "--set-slot" && i + 1 < argc)
                currentSlot = juce::String (argv[++i]).getIntValue();
            else if (arg == "--set-state" && i + 1 < argc)
                slotOps.push_back ({ "state", argv[++i], currentSlot });
            else if (arg == "--set-inst" && i + 1 < argc)
                slotOps.push_back ({ "inst", argv[++i], currentSlot });
            else if (arg == "--set-channel" && i + 1 < argc)
                slotOps.push_back ({ "channel", argv[++i], currentSlot });
            else if ((arg == "--set-bars" || arg == "--set-mode" || arg == "--set-chords"
                      || arg == "--set-mask-span" || arg == "--select-preset" || arg == "--preset"
                      || arg == "--add-subtrack" || arg == "--sidecar-url" || arg == "--import-midi"
                      || arg == "--host-bpm" || arg == "--host-timesig" || arg == "--set-daw-sync"
                      || arg == "--filter-instruments" || arg == "--regen-slot"
                      || arg == "--active-slot" || arg == "--export-full" || arg == "--export-active")
                     && i + 1 < argc)
                ++i;
        }
    }

    juce::ScopedJuceInitialiser_GUI juceInit;

    MidiMasterAudioProcessor processor;
    MidiMasterAudioProcessorEditor editor (processor, false);
    auto& model = processor.getArrangement();

    // 1. Sidecar connectivity (fast timeout; offline is a valid state).
    if (options.sidecarUrl.isNotEmpty())
        model.sidecarUrl = options.sidecarUrl;
    probeSidecar (model);

    // 2. MIDI import.
    if (options.importMidi.isNotEmpty())
    {
        juce::String error;
        if (! model.importMidiFile (juce::File (options.importMidi), error))
            model.lastError = error;
    }

    // 3. Preset / mode / bars / tempo.
    // Import is authoritative for track/slot fidelity. If both flags are present,
    // apply the preset metadata but do not replace the imported slot roster.
    if (options.selectPreset.isNotEmpty())
    {
        if (options.importMidi.isNotEmpty())
            model.presetName = options.selectPreset;
        else
        {
            juce::String error;
            if (! model.selectPreset (options.selectPreset, error))
                model.lastWarning = error;
        }
    }
    if (options.setMode.isNotEmpty())
        model.setMode (options.setMode);
    if (options.setBars.isNotEmpty())
        model.setBars (options.setBars.getIntValue());
    if (options.setDawSync.isNotEmpty())
        model.setDawSync (options.setDawSync != "0" && ! options.setDawSync.equalsIgnoreCase ("false"));
    if (options.hostBpm.isNotEmpty())
        model.applyHostTempo (options.hostBpm.getDoubleValue(),
                              options.hostTimeSig.isNotEmpty() ? options.hostTimeSig
                                                               : model.getTimeSignature());

    // 4. Chords and mask.
    if (options.setChords.isNotEmpty())
        model.setChordsFromText (options.setChords);
    if (options.autoDetectChords)
        model.detectChords (false);
    if (options.setMaskSpan.isNotEmpty())
        model.parseAndSetMaskSpan (options.setMaskSpan);
    if (options.maskSpan.isNotEmpty())
        model.parseAndSetMaskSpan (options.maskSpan);

    // 5. Matrix edits.
    if (options.addSubtrack.isNotEmpty())
        model.addSubtrackForRoleName (options.addSubtrack);
    for (const auto& op : slotOps)
    {
        if (op.kind == "state")
            model.setSlotState (op.slot, op.value.toUpperCase());
        else if (op.kind == "inst")
        {
            const int instId = op.value.getIntValue();
            if (instId >= 0 && instId < midimaster::kNumInstruments)
                model.setSlotInstrument (op.slot, instId);
        }
        else if (op.kind == "channel")
            model.setSlotChannel (op.slot, op.value.getIntValue());
    }
    if (options.slotStates.isNotEmpty())
        applySlotStates (model, options.slotStates);
    if (options.toggleState.isNotEmpty())
        applySlotStates (model, options.toggleState);
    if (options.filterInstruments.isNotEmpty())
        model.instrumentFilter = options.filterInstruments;

    // 6. Sampling / expression controls.
    if (options.creativity.isNotEmpty())
        model.setCreativity (static_cast<float> (options.creativity.getDoubleValue()));
    if (options.density.isNotEmpty())
        model.setDensity (options.density);
    if (options.expression.isNotEmpty())
        model.setExpressionDepth (static_cast<float> (options.expression.getDoubleValue()));
    if (options.showExpressionOverlays.isNotEmpty())
        model.expressionOverlaysVisible = options.showExpressionOverlays != "0";

    // 7. Generation.
    if (options.regenSlot.isNotEmpty())
    {
        const int target = options.regenSlot.getIntValue();
        juce::String error;
        if (! runGeneration (model, target, true, error))
            model.lastError = error;
    }
    if (options.generate || options.triggerGenerate)
    {
        juce::String error;
        if (! runGeneration (model, -1, false, error))
            model.lastError = error;
    }

    // 8. Export.
    if (options.activeSlot.isNotEmpty())
        model.activeSlot = options.activeSlot.getIntValue();
    if (options.exportFull.isNotEmpty())
    {
        juce::String error;
        if (! model.exportMidiFile (juce::File (options.exportFull), false, error))
            model.lastError = error;
    }
    if (options.exportActive.isNotEmpty())
    {
        juce::String error;
        if (! model.exportMidiFile (juce::File (options.exportActive), true, error))
            model.lastError = error;
    }

    // 9. Audition toggle (UI transport state; host probe exercises the audio engine).
    if (options.toggleAudition)
        model.toggleAudition();

    // Keep APVTS in sync with the model so the visible attachments agree.
    if (auto* p = processor.getAPVTS().getParameter ("creativity"))
        p->setValueNotifyingHost (model.creativity);
    if (auto* p = processor.getAPVTS().getParameter ("noteDensity"))
        p->setValueNotifyingHost (model.noteDensity);
    if (auto* p = processor.getAPVTS().getParameter ("expressionDepth"))
        p->setValueNotifyingHost (model.expressionDepth);
    if (auto* p = processor.getAPVTS().getParameter ("dawSync"))
        p->setValueNotifyingHost (model.dawSync ? 1.0f : 0.0f);

    editor.refreshFromModel();

    // Always render once: the JSON render counters must describe a real paint pass.
    const auto image = renderEditorImage (editor);
    if (! image.isValid()
        || image.getWidth() != editor.getWidth()
        || image.getHeight() != editor.getHeight()
        || isBlankImage (image))
    {
        std::cerr << "[FAIL] Could not render a non-blank MidiMaster editor image" << std::endl;
        return 1;
    }

    if (options.outputPng.isNotEmpty())
    {
        auto stream = juce::File (options.outputPng).createOutputStream();
        if (stream == nullptr)
        {
            std::cerr << "[FAIL] Could not open PNG output: " << options.outputPng << std::endl;
            return 1;
        }
        juce::PNGImageFormat png;
        if (! png.writeImageToStream (image, *stream))
        {
            std::cerr << "[FAIL] Could not write PNG: " << options.outputPng << std::endl;
            return 1;
        }
    }

    if (options.json)
        std::cout << juce::JSON::toString (buildReport (editor, image)) << std::endl;

    return 0;
}
