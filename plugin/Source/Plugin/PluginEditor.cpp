#include "Plugin/PluginEditor.h"
#include "Core/InstrumentCatalog.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <thread>

namespace
{
const auto background = juce::Colour (0xff0b1120);
const auto panel = juce::Colour (0xff111c2e);
const auto panelEdge = juce::Colour (0xff26364d);
const auto teal = juce::Colour (0xff2dd4bf);
const auto amber = juce::Colour (0xfff59e0b);
const auto purple = juce::Colour (0xffa78bfa);
const auto mutedText = juce::Colour (0xff64748b);

void styleButton (juce::TextButton& button, juce::Colour colour)
{
    button.setColour (juce::TextButton::buttonColourId, colour.withAlpha (0.18f));
    button.setColour (juce::TextButton::buttonOnColourId, colour.withAlpha (0.32f));
    button.setColour (juce::TextButton::textColourOffId, juce::Colour (0xffe2e8f0));
    button.setColour (juce::TextButton::textColourOnId, juce::Colours::white);
}

void styleCombo (juce::ComboBox& box)
{
    box.setColour (juce::ComboBox::backgroundColourId, juce::Colour (0xff0b1423));
    box.setColour (juce::ComboBox::outlineColourId, panelEdge);
    box.setColour (juce::ComboBox::textColourId, juce::Colour (0xffe2e8f0));
    box.setColour (juce::ComboBox::arrowColourId, teal);
}

juce::var postJson (const juce::String& baseUrl, const juce::String& path,
                    const juce::var& payload, int& status)
{
    auto url = juce::URL (baseUrl + path).withPOSTData (juce::JSON::toString (payload));
    auto options = juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inPostData)
                       .withExtraHeaders ("Content-Type: application/json\r\n")
                       .withConnectionTimeoutMs (600000)
                       .withStatusCode (&status);
    auto stream = url.createInputStream (options);
    if (stream == nullptr)
        return {};
    return juce::JSON::parse (stream->readEntireStreamAsString());
}

juce::Colour stateColour (const juce::String& state)
{
    if (state == "LOCK")   return teal;
    if (state == "INFILL") return amber;
    return mutedText;
}

bool isTicked (const midimaster::TrackSlot& slot)
{
    return ! slot.isMuted() && slot.state != "LOCK";
}

void drawDashedVertical (juce::Graphics& g, float x, float top, float bottom,
                         juce::Colour colour, float dashLength = 5.0f, float gap = 4.0f)
{
    g.setColour (colour);
    for (float y = top; y < bottom; y += dashLength + gap)
        g.drawLine (x, y, x, juce::jmin (bottom, y + dashLength), 1.2f);
}

juce::String chordDisplayText (const juce::String& raw, const juce::String& normalized)
{
    if (raw.isNotEmpty())
        return raw;
    if (normalized == "CHORD_NONE")
        return {};
    if (normalized.startsWith ("CHORD_"))
        return normalized.fromFirstOccurrenceOf ("CHORD_", false, false)
                        .replaceCharacter ('_', ' ');
    return normalized;
}
} // namespace

MidiMasterAudioProcessorEditor::MidiMasterAudioProcessorEditor (MidiMasterAudioProcessor& p,
                                                               bool enableSidecarHealthPoll)
    : AudioProcessorEditor (&p), audioProcessor (p)
{
    setSize (1120, 720);
    setResizable (false, false);

    titleLabel.setText ("MidiMaster Standalone", juce::dontSendNotification);
    titleLabel.setFont (juce::FontOptions (16.0f, juce::Font::bold));
    titleLabel.setColour (juce::Label::textColourId, juce::Colour (0xfff8fafc));
    addAndMakeVisible (titleLabel);

    styleButton (importButton, teal);
    styleButton (soundFontButton, amber);
    styleButton (exportMidiButton, purple);
    styleButton (generateButton, amber);
    styleButton (acceptButton, teal);
    styleButton (playButton, teal);
    styleButton (stopButton, purple);
    styleButton (addInstrumentButton, amber);

    importButton.onClick = [this] { importMidi(); };
    soundFontButton.onClick = [this] { chooseSoundFont(); };
    exportMidiButton.onClick = [this] { exportMidi(); };
    generateButton.onClick = [this] { generateMidi(); };
    acceptButton.onClick =
        [this]
        {
            if (selectedVariant < 0 || selectedVariant >= static_cast<int> (variants.size()))
            {
                updateStatus ("Generate variants first, then Accept one of them.", amber);
                return;
            }
            ++generationRevision;
            acceptedVariant = selectedVariant;
            exportSlots = model().getSlots();
            previewActive = false;
            rebuildVariantButtons();
            updateStatus ("Accepted variant " + juce::String (acceptedVariant + 1)
                              + " | ready to Export .mid",
                          teal);
        };
    playButton.setTooltip ("Play / pause preview");
    stopButton.setTooltip ("Stop and return to the start");
    playButton.onClick = [this]
    {
        if (auditioning)
        {
            auditionPausedMs = juce::Time::getMillisecondCounterHiRes() - auditionStartMs;
            stopAudition();
        }
        else
        {
            startAudition();
        }
    };
    stopButton.onClick = [this]
    {
        auditionPausedMs = 0.0;
        auditionCursor = 0;
        stopAudition();
    };
    addInstrumentButton.onClick = [this] { addSelectedInstrument(); };

    variantCountBox.addItem ("1 version", 1);
    for (int count = 2; count <= 6; ++count)
        variantCountBox.addItem (juce::String (count) + " versions", count);
    variantCountBox.setSelectedId (3, juce::dontSendNotification);
    variantCountBox.setTooltip ("Choose how many ranked versions to generate (1-6)");
    styleCombo (variantCountBox);
    addAndMakeVisible (variantCountBox);

    for (auto* button : { &importButton, &soundFontButton, &exportMidiButton, &generateButton,
                          &acceptButton, &playButton, &stopButton, &addInstrumentButton })
        addAndMakeVisible (*button);

    for (auto& button : variantButtons)
    {
        styleButton (button, amber);
        button.setVisible (false);
        addAndMakeVisible (button);
    }
    for (int i = 0; i < 6; ++i)
    {
        variantButtons[i].onClick = [this, i]
        {
            if (i < static_cast<int> (variants.size()))
                previewVariant (i);
        };
    }

    for (int id = 0; id < midimaster::kNumInstruments; ++id)
        addInstrumentBox.addItem (juce::String (id) + " | " + midimaster::instrumentName (id), id + 1);
    addInstrumentBox.setSelectedId (130, juce::dontSendNotification);
    styleCombo (addInstrumentBox);
    addAndMakeVisible (addInstrumentBox);

    progressionLabel.setText ("CHORDS (one per selected bar)", juce::dontSendNotification);
    progressionLabel.setColour (juce::Label::textColourId, juce::Colour (0xffcbd5e1));
    progressionLabel.setFont (juce::FontOptions (10.0f, juce::Font::bold));
    addAndMakeVisible (progressionLabel);
    progressionEditor.setTextToShowWhenEmpty ("Optional: C#m F#m | blank = infer from locked tracks",
                                               juce::Colour (0xff64748b));
    progressionEditor.setColour (juce::TextEditor::backgroundColourId, juce::Colour (0xff0b1423));
    progressionEditor.setColour (juce::TextEditor::textColourId, juce::Colour (0xffe2e8f0));
    progressionEditor.setColour (juce::TextEditor::outlineColourId, panelEdge);
    progressionEditor.setColour (juce::TextEditor::focusedOutlineColourId, teal);
    progressionEditor.setTooltip ("Optional manual chord progression. Enter exactly one chord per selected bar, e.g. C#m F#m. Leave blank to use confidence-gated harmony from locked tracks.");
    addAndMakeVisible (progressionEditor);

    deviceBox.addItem ("Auto", 1);
    deviceBox.addItem ("CPU", 2);
    deviceBox.addItem ("GPU (CUDA)", 3);
    deviceBox.addItem ("GPU (DirectML)", 4);
    deviceBox.setItemEnabled (3, false);
    deviceBox.setItemEnabled (4, false);
    deviceBox.setSelectedId (1, juce::dontSendNotification);
    deviceBox.setTooltip ("Inference device for the local sidecar. GPU reloads the model.");
    styleCombo (deviceBox);
    deviceBox.onChange = [this] { changeInferenceDevice(); };
    addAndMakeVisible (deviceBox);

    tracksLabel.setText ("INSTRUMENTS | tick to (re)generate in selected bars", juce::dontSendNotification);
    tracksLabel.setColour (juce::Label::textColourId, juce::Colour (0xffcbd5e1));
    tracksLabel.setFont (juce::FontOptions (11.0f, juce::Font::bold));
    addAndMakeVisible (tracksLabel);

    variantHintLabel.setText ("1) Drag bars  2) Tick instruments  3) Generate  4) Play  5) Accept  6) Export",
                              juce::dontSendNotification);
    variantHintLabel.setColour (juce::Label::textColourId, juce::Colour (0xff94a3b8));
    variantHintLabel.setFont (juce::FontOptions (10.0f));
    addAndMakeVisible (variantHintLabel);

    statusLabel.setColour (juce::Label::textColourId, juce::Colour (0xff94a3b8));
    statusLabel.setFont (juce::FontOptions (10.5f));
    addAndMakeVisible (statusLabel);

    refreshFromModel();
    applySoundFontStatus();
    updateStatus (audioProcessor.isGmSoundFontLoaded()
                      ? "GM SoundFont ready | " + audioProcessor.getSoundFontName()
                      : "Using preview SF2 | click SoundFont to load a full GM .sf2",
                  audioProcessor.isGmSoundFontLoaded() ? teal : amber);

    if (enableSidecarHealthPoll)
    {
        const auto healthUrl = model().sidecarUrl + "/health";
        juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
        std::thread ([safeThis, healthUrl]
        {
            juce::String response;
            auto stream = juce::URL (healthUrl).createInputStream (
                juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inAddress).withConnectionTimeoutMs (1500));
            if (stream != nullptr)
                response = stream->readEntireStreamAsString();
            const bool ok = response.contains ("\"status\":\"ok\"") || response.contains ("\"status\": \"ok\"");
            juce::String backend { "Local Sidecar" };
            const auto parsed = juce::JSON::parse (response);
            if (auto* object = parsed.getDynamicObject())
            {
                auto device = object->getProperty ("device_backend").toString();
                if (device.isEmpty())
                    device = object->getProperty ("device").toString();
                if (device == "privateuseone")
                    device = "dml";
                if (device.isNotEmpty())
                    backend = "Sidecar (" + device.toUpperCase() + ")";
            }
            juce::MessageManager::callAsync ([safeThis, ok, backend, parsed]
            {
                if (safeThis != nullptr)
                    safeThis->applySidecarHealth (parsed, ok, backend);
            });
        }).detach();
    }
}

MidiMasterAudioProcessorEditor::~MidiMasterAudioProcessorEditor()
{
    stopAudition();
    if (previewActive)
        model().getSlots() = exportSlots;
}

void MidiMasterAudioProcessorEditor::refreshFromModel()
{
    applySoundFontStatus();

    if (variants.empty())
    {
        const int ticked = static_cast<int> (std::count_if (model().getSlots().begin(),
                                                           model().getSlots().end(),
                                                           [] (const auto& slot) { return isTicked (slot); }));
        variantHintLabel.setText (ticked > 0
                                      ? juce::String (ticked) + " instrument(s) ticked | Generate to get 3 ranked options"
                                      : "1) Drag bars  2) Tick instruments  3) Generate  4) Play  5) Accept  6) Export",
                                  juce::dontSendNotification);
    }
    else
    {
        variantHintLabel.setText ("Audition each variant, then Accept the one you want | Export writes that version",
                                  juce::dontSendNotification);
    }

    syncLayerRows();
    layoutLayerRows();
    rebuildVariantButtons();
    repaint();
}

void MidiMasterAudioProcessorEditor::syncLayerRows()
{
    const auto& slots = model().getSlots();
    const size_t maxVisible = 16;
    const size_t targetCount = juce::jmin (maxVisible, slots.size());

    while (layerRows.size() > targetCount)
        layerRows.pop_back();

    while (layerRows.size() < targetCount)
    {
        auto row = std::make_unique<LayerRow>();
        row->tick.setColour (juce::ToggleButton::textColourId, juce::Colour (0xffe2e8f0));
        row->tick.setColour (juce::ToggleButton::tickColourId, amber);
        row->tick.setColour (juce::ToggleButton::tickDisabledColourId, mutedText);
        addAndMakeVisible (row->tick);
        row->tick.onClick = [this, raw = row.get()]
        {
            const int sIdx = raw->slotIdx;
            const bool on = raw->tick.getToggleState();
            model().setSlotState (sIdx, on ? "INFILL" : "LOCK");
            if (previewActive)
                for (auto& slot : exportSlots)
                    if (slot.slotIdx == sIdx)
                        slot.state = on ? "INFILL" : "LOCK";
            ++generationRevision;
            model().activeSlot = sIdx;
            model().setMode (on ? "FIM Infill" : "New Arrangement");
            refreshFromModel();
        };
        layerRows.push_back (std::move (row));
    }

    for (size_t i = 0; i < targetCount; ++i)
    {
        const auto& slot = slots[i];
        auto& row = *layerRows[i];
        row.slotIdx = slot.slotIdx;
        const bool active = isTicked (slot);
        row.tick.setToggleState (active, juce::dontSendNotification);
        row.tick.setButtonText (juce::String (slot.instId) + " | " + slot.label
                                + "  (" + juce::String (slot.noteCount()) + "n)");
        row.tick.setColour (juce::ToggleButton::textColourId,
                            slot.isMuted() ? mutedText : (active ? juce::Colour (0xfffbbf24)
                                                                 : juce::Colour (0xffe2e8f0)));
    }
}

void MidiMasterAudioProcessorEditor::layoutLayerRows()
{
    const auto area = matrixBounds();
    const int top = area.getY() + 72;
    const int available = area.getBottom() - 12 - top;
    const int count = static_cast<int> (layerRows.size());
    const int rowHeight = count <= 0 ? 25 : juce::jlimit (22, 27, available / count);

    for (int i = 0; i < count; ++i)
    {
        const int y = top + i * rowHeight;
        layerRows[static_cast<size_t> (i)]->tick.setBounds (14, y, trackHeaderWidth() - 26, rowHeight - 2);
    }
}

void MidiMasterAudioProcessorEditor::rebuildVariantButtons()
{
    for (int i = 0; i < 6; ++i)
    {
        auto& button = variantButtons[i];
        if (i < static_cast<int> (variants.size()))
        {
            const auto& variant = variants[static_cast<size_t> (i)];
            button.setVisible (true);
            button.setButtonText (juce::String (i + 1) + " | " + juce::String (variant.score, 2));
            styleButton (button, i == selectedVariant ? teal : amber);
            button.setToggleState (i == selectedVariant, juce::dontSendNotification);
        }
        else
        {
            button.setVisible (false);
        }
    }
    acceptButton.setEnabled (selectedVariant >= 0 && selectedVariant < static_cast<int> (variants.size()));
    acceptButton.setButtonText (acceptedVariant >= 0 ? "Accepted" : "Accept");
    styleButton (acceptButton, acceptedVariant >= 0 ? teal : amber);
    generateButton.setButtonText (variants.empty() ? "Generate" : "Generate again");
}

void MidiMasterAudioProcessorEditor::updateStatus (const juce::String& text, juce::Colour colour)
{
    statusLabel.setText (text, juce::dontSendNotification);
    statusLabel.setColour (juce::Label::textColourId, colour);
}

void MidiMasterAudioProcessorEditor::applySoundFontStatus()
{
    auto& arrangement = model();
    arrangement.soundFontReady = audioProcessor.isSf2EngineReady();
    arrangement.soundFontIsGm = audioProcessor.isGmSoundFontLoaded();
    arrangement.soundFontName = audioProcessor.getSoundFontName();
    const auto prefix = arrangement.soundFontIsGm ? "GM: " : "SF2: ";
    soundFontButton.setButtonText (prefix + arrangement.soundFontName + " | change");
    soundFontButton.setTooltip (prefix + arrangement.soundFontName + " | click to choose another .sf2");
    styleButton (soundFontButton, arrangement.soundFontIsGm ? teal : amber);
}

void MidiMasterAudioProcessorEditor::selectDeviceBoxItem (const juce::String& device)
{
    const int itemId = device == "cpu" ? 2 : (device == "cuda" ? 3 : (device == "dml" ? 4 : 1));
    if (deviceBox.getSelectedId() == itemId)
        return;
    suppressDeviceSelection = true;
    deviceBox.setSelectedId (itemId, juce::dontSendNotification);
    suppressDeviceSelection = false;
}

void MidiMasterAudioProcessorEditor::applySidecarHealth (const juce::var& payload, bool ok,
                                                         const juce::String& backend)
{
    auto& arrangement = model();
    arrangement.sidecarConnected = ok;
    arrangement.sidecarBackend = ok ? backend : "offline";
    arrangement.sidecarStatusText = ok ? backend : "Sidecar offline";

    juce::String activeName;
    if (auto* object = payload.getDynamicObject())
    {
        sidecarCheckpointPath = object->getProperty ("checkpoint_path").toString();
        sidecarProfile = object->getProperty ("profile").toString();
        sidecarIsFallback = static_cast<bool> (object->getProperty ("is_fallback"));
        const auto requested = object->getProperty ("requested_device").toString();
        sidecarRequestedDevice = requested.isNotEmpty() ? requested : "auto";
        activeName = object->getProperty ("device_name").toString();

        if (auto* devices = object->getProperty ("devices").getArray())
        {
            for (const auto& entry : *devices)
            {
                const auto id = entry.getProperty ("id", {}).toString();
                const bool available = static_cast<bool> (entry.getProperty ("available", false));
                if (id == "cuda")
                    sidecarCudaAvailable = available;
                else if (id == "dml")
                    sidecarDmlAvailable = available;
            }
        }

        deviceBox.setItemEnabled (3, sidecarCudaAvailable);
        deviceBox.setItemEnabled (4, sidecarDmlAvailable);
        selectDeviceBoxItem (sidecarRequestedDevice);
    }

    if (! ok)
        updateStatus ("Sidecar offline | run: python -m sidecar", amber);
    else if (activeName.isNotEmpty())
        updateStatus (backend + " | " + activeName + " | Open .mid, drag bars, tick instruments", teal);
    else
        updateStatus (backend + " | Open .mid, drag bars, tick instruments", teal);

    refreshFromModel();
}

void MidiMasterAudioProcessorEditor::changeInferenceDevice()
{
    if (suppressDeviceSelection)
        return;

    const int itemId = deviceBox.getSelectedId();
    const juce::String target = itemId == 2 ? "cpu"
                              : itemId == 3 ? "cuda"
                              : itemId == 4 ? "dml"
                                            : "auto";
    if (target == sidecarRequestedDevice)
        return;

    if ((target == "cuda" && ! sidecarCudaAvailable)
        || (target == "dml" && ! sidecarDmlAvailable))
    {
        updateStatus (deviceBox.getText() + " is not available in this build | using "
                          + sidecarRequestedDevice,
                      amber);
        selectDeviceBoxItem (sidecarRequestedDevice);
        return;
    }

    if (! generateButton.isEnabled())
    {
        updateStatus ("Wait for the current generation to finish before switching device.", amber);
        selectDeviceBoxItem (sidecarRequestedDevice);
        return;
    }

    auto* object = new juce::DynamicObject();
    const bool fallback = sidecarIsFallback || sidecarCheckpointPath.isEmpty();
    object->setProperty ("fallback", fallback);
    if (fallback)
        object->setProperty ("profile", sidecarProfile.isNotEmpty() ? sidecarProfile : juce::String ("tiny"));
    else
        object->setProperty ("ckpt_dir", sidecarCheckpointPath);
    object->setProperty ("device", target);
    const juce::var payload (object);
    const auto url = model().sidecarUrl;
    const auto label = deviceBox.getText();

    deviceBox.setEnabled (false);
    updateStatus ("Switching inference to " + label + " | reloading model...", amber);

    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    std::thread ([safeThis, url, payload, target, label]
    {
        int httpStatus = 0;
        const auto result = postJson (url, "/models/load", payload, httpStatus);
        const bool ok = httpStatus >= 200 && httpStatus < 300;
        juce::String error;
        if (! ok)
        {
            error = result.getProperty ("detail", {}).toString();
            if (error.isEmpty())
                error = httpStatus == 0 ? "Sidecar offline | run: python -m sidecar"
                                        : "HTTP " + juce::String (httpStatus);
        }
        const auto activeName = result.getProperty ("device_name", {}).toString();

        juce::MessageManager::callAsync ([safeThis, ok, target, label, activeName, error]
        {
            if (safeThis == nullptr)
                return;
            safeThis->deviceBox.setEnabled (true);
            if (ok)
            {
                safeThis->sidecarRequestedDevice = target;
                safeThis->updateStatus ("Inference device: " + label
                                            + (activeName.isNotEmpty() ? " | " + activeName : ""),
                                        teal);
                safeThis->refreshFromModel();
            }
            else
            {
                safeThis->updateStatus ("Device switch failed: " + error, amber);
                safeThis->selectDeviceBoxItem (safeThis->sidecarRequestedDevice);
            }
        });
    }).detach();
}

void MidiMasterAudioProcessorEditor::importMidi()
{
    fileChooser = std::make_unique<juce::FileChooser> ("Open a MIDI arrangement", juce::File {}, "*.mid;*.midi");
    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    fileChooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                              [safeThis] (const juce::FileChooser& chooser)
    {
        if (safeThis == nullptr)
            return;
        safeThis->sourceMidi = chooser.getResult();
        if (safeThis->sourceMidi.existsAsFile())
        {
            juce::String error;
            if (safeThis->model().importMidiFile (safeThis->sourceMidi, error))
            {
                ++safeThis->generationRevision;
                safeThis->variants.clear();
                safeThis->selectedVariant = -1;
                safeThis->acceptedVariant = -1;
                safeThis->exportSlots.clear();
                safeThis->previewActive = false;
                const int maxMask = juce::jmax (0, juce::jmin (7, safeThis->model().totalBars - 1));
                safeThis->model().setMaskSpan (0, maxMask);
                safeThis->model().activeSlot = 0;
                safeThis->updateStatus ("Opened " + safeThis->sourceMidi.getFileName()
                                            + " | drag bars " + juce::String (1) + "-"
                                            + juce::String (maxMask + 1)
                                            + " on the ruler, then tick instruments",
                                        teal);
            }
            else
                safeThis->updateStatus (error, amber);
            safeThis->refreshFromModel();
        }
        safeThis->fileChooser.reset();
    });
}

void MidiMasterAudioProcessorEditor::exportMidi()
{
    fileChooser = std::make_unique<juce::FileChooser> ("Export MIDI arrangement",
                                                      juce::File::getSpecialLocation (juce::File::userDesktopDirectory)
                                                          .getChildFile ("MidiMaster_Arrangement.mid"),
                                                      "*.mid");
    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    fileChooser->launchAsync (juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles,
                              [safeThis] (const juce::FileChooser& chooser)
    {
        if (safeThis == nullptr)
            return;
        auto target = chooser.getResult();
        if (target != juce::File {})
        {
            if (! target.hasFileExtension (".mid"))
                target = target.withFileExtension (".mid");
            juce::String error;
            auto exportModel = safeThis->model();
            if (safeThis->previewActive)
                exportModel.getSlots() = safeThis->exportSlots;
            if (exportModel.exportMidiFile (target, false, error))
                safeThis->updateStatus ("Exported " + target.getFileName()
                                            + " | open it in MuseScore/Cubase to verify",
                                        teal);
            else
                safeThis->updateStatus (error, amber);
        }
        safeThis->fileChooser.reset();
    });
}

void MidiMasterAudioProcessorEditor::addSelectedInstrument()
{
    const int instrumentId = addInstrumentBox.getSelectedId() - 1;
    const int slotIdx = model().addInstrumentSlot (instrumentId);
    if (slotIdx < 0)
    {
        updateStatus (model().lastWarning.isNotEmpty() ? model().lastWarning
                                                       : "Could not add instrument",
                      amber);
        return;
    }
    if (previewActive)
        if (const auto* added = model().findSlot (slotIdx))
            exportSlots.push_back (*added);
    ++generationRevision;
    model().setMode ("FIM Infill");
    updateStatus ("Added " + midimaster::instrumentName (instrumentId) + " ("
                      + juce::String (instrumentId) + ") | ticked for generation",
                  teal);
    refreshFromModel();
}

void MidiMasterAudioProcessorEditor::chooseSoundFont()
{
    fileChooser = std::make_unique<juce::FileChooser> ("Choose a General MIDI SoundFont", juce::File {}, "*.sf2");
    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    fileChooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                              [safeThis] (const juce::FileChooser& chooser)
    {
        if (safeThis == nullptr)
            return;
        const auto file = chooser.getResult();
        if (file.existsAsFile())
        {
            if (safeThis->audioProcessor.loadSoundFontFromFile (file))
            {
                safeThis->model().soundFontPath = file.getFullPathName();
                safeThis->applySoundFontStatus();
                safeThis->updateStatus ("Loaded SoundFont " + file.getFileName() + " ("
                                            + juce::String (safeThis->audioProcessor.getSoundFontPresetCount())
                                            + " presets) | audition uses real GM voices",
                                        teal);
            }
            else
            {
                safeThis->updateStatus ("Could not load " + file.getFileName()
                                            + " | falling back to bundled preview",
                                        amber);
            }
            safeThis->refreshFromModel();
        }
        safeThis->fileChooser.reset();
    });
}

void MidiMasterAudioProcessorEditor::generateMidi()
{
    std::vector<int> targets;
    for (const auto& slot : model().getSlots())
        if (isTicked (slot))
            targets.push_back (slot.slotIdx);

    if (targets.empty())
    {
        updateStatus ("Tick at least one instrument to generate in the selected bars.", amber);
        return;
    }

    const auto url = model().sidecarUrl;
    auto generationModel = model();
    if (previewActive)
        generationModel.getSlots() = exportSlots;
    const int requestedVariants = juce::jlimit (1, 6, variantCountBox.getSelectedId());
    auto payload = generationModel.buildVariantsPayload (targets, requestedVariants);
    const auto progressionText = progressionEditor.getText().trim();
    if (progressionText.isNotEmpty())
    {
        juce::StringArray progression;
        progression.addTokens (progressionText, " ,;|", "\"");
        progression.removeEmptyStrings();
        const int selectedBars = model().maskEnd - model().maskStart + 1;
        if (progression.size() != selectedBars)
        {
            updateStatus ("Enter exactly " + juce::String (selectedBars) + " chord(s), one per selected bar.", amber);
            return;
        }
        if (auto* object = payload.getDynamicObject())
        {
            juce::Array<juce::var> chords;
            for (const auto& chord : progression)
                chords.add (chord);
            object->setProperty ("chords", chords);
        }
    }
    const auto revision = ++generationRevision;
    generateButton.setEnabled (false);
    stopAudition();
    updateStatus ("Generating " + juce::String (requestedVariants) + " ranked options for " + juce::String (static_cast<int> (targets.size()))
                      + " instrument(s), bars " + juce::String (model().maskStart + 1) + "-"
                      + juce::String (model().maskEnd + 1) + "...",
                  amber);
    repaint();

    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    std::thread ([safeThis, url, payload, revision]
    {
        int httpStatus = 0;
        const auto result = postJson (url, "/generate", payload, httpStatus);
        const bool ok = httpStatus >= 200 && httpStatus < 300;
        juce::String error;
        if (! ok)
        {
            error = result.getProperty ("detail", {}).toString();
            if (error.isEmpty())
                error = httpStatus == 0 ? "Sidecar offline | run: python -m sidecar"
                                        : "Generation failed (HTTP " + juce::String (httpStatus) + ")";
        }

        std::vector<MidiMasterAudioProcessorEditor::VariantView> parsed;
        if (ok)
        {
            if (auto* array = result.getProperty ("variants", {}).getArray())
            {
                for (const auto& item : *array)
                {
                    VariantView variant;
                    variant.slots = item.getProperty ("slots", {});
                    variant.score = static_cast<double> (item.getProperty ("score", 0.0));
                    variant.temperature = static_cast<double> (item.getProperty ("temperature", 0.0));
                    variant.notes = static_cast<int> (item.getProperty ("generated_note_count", 0));
                    if (variant.slots.isArray() && ! variant.slots.getArray()->isEmpty())
                        parsed.push_back (std::move (variant));
                }
            }
            if (parsed.empty())
            {
                VariantView variant;
                variant.slots = result.getProperty ("slots", {});
                variant.score = 0.0;
                if (variant.slots.isArray() && ! variant.slots.getArray()->isEmpty())
                    parsed.push_back (std::move (variant));
            }
            if (parsed.empty())
                error = "Sidecar returned no variant slots";
        }

        juce::MessageManager::callAsync ([safeThis, parsed, error, revision] () mutable
        {
            if (safeThis == nullptr)
                return;
            safeThis->generateButton.setEnabled (true);
            if (revision != safeThis->generationRevision)
            {
                safeThis->updateStatus ("Generation result discarded after arrangement changed", amber);
                return;
            }
            if (! error.isEmpty())
            {
                safeThis->updateStatus (error, amber);
                safeThis->rebuildVariantButtons();
                return;
            }

            auto previewModel = safeThis->model();
            if (safeThis->previewActive)
                previewModel.getSlots() = safeThis->exportSlots;
            juce::String mergeError;
            if (! previewModel.mergeGeneratedSlots (parsed.front().slots, mergeError, false, -1))
            {
                safeThis->updateStatus (mergeError.isNotEmpty() ? mergeError : "Could not preview variant", amber);
                return;
            }
            if (! safeThis->previewActive)
                safeThis->exportSlots = safeThis->model().getSlots();
            safeThis->model().getSlots() = previewModel.getSlots();
            safeThis->previewActive = true;
            safeThis->variants = std::move (parsed);
            safeThis->selectedVariant = 0;
            safeThis->acceptedVariant = -1;
            safeThis->model().setMode ("FIM Infill");
            safeThis->rebuildVariantButtons();
            if (! mergeError.isEmpty())
                safeThis->updateStatus (mergeError, amber);
            else
                safeThis->updateStatus (juce::String (static_cast<int> (safeThis->variants.size()))
                                            + " ranked options ready | click a version to audition, then Accept",
                                        teal);
            safeThis->refreshFromModel();
        });
    }).detach();
}

void MidiMasterAudioProcessorEditor::previewVariant (int index)
{
    if (index < 0 || index >= static_cast<int> (variants.size()))
        return;

    auto previewModel = model();
    if (previewActive)
        previewModel.getSlots() = exportSlots;
    juce::String error;
    if (! previewModel.mergeGeneratedSlots (variants[static_cast<size_t> (index)].slots, error, false, -1))
    {
        updateStatus (error.isNotEmpty() ? error : "Could not audition this variant", amber);
        return;
    }
    if (! previewActive)
        exportSlots = model().getSlots();
    model().getSlots() = previewModel.getSlots();
    previewActive = true;
    selectedVariant = index;
    acceptedVariant = -1;
    model().setMode ("FIM Infill");
    rebuildVariantButtons();
    refreshFromModel();
    startAudition();
    updateStatus ("Auditioning variant " + juce::String (index + 1) + " | score "
                      + juce::String (variants[static_cast<size_t> (index)].score, 2)
                      + " | press Accept if you like it",
                  teal);
}

void MidiMasterAudioProcessorEditor::startAudition()
{
    if (! auditionEvents.empty() && auditionPausedMs > 0.0)
    {
        auditionStartMs = juce::Time::getMillisecondCounterHiRes() - auditionPausedMs;
        auditioning = true;
        model().auditionPlaying = true;
        playButton.setButtonText ("Pause");
        startTimer (10);
        repaint();
        return;
    }
    stopAudition();
    auditionPausedMs = 0.0;
    auditionCursor = 0;
    auditionEvents.clear();
    auditionEvents.clear();

    const double bpm = juce::jlimit (20.0, 400.0, model().dawSync ? model().hostBpm : model().manualBpm);
    const double ticksPerBeat = juce::jmax (1, model().ticksPerBeat);
    const double msPerTick = 60000.0 / (bpm * ticksPerBeat);

    std::map<int, int> programByChannel;
    for (const auto& slot : model().getSlots())
    {
        if (slot.isMuted() || slot.notes.empty())
            continue;
        const int channel = juce::jlimit (1, 16, slot.isDrum ? 10 : slot.channel);
        programByChannel[channel] = slot.isDrum ? 0 : midimaster::gmProgramForInstrument (slot.instId);
        for (const auto& note : slot.notes)
        {
            AuditionEvent on;
            on.timeMs = juce::jmax (0.0, static_cast<double> (note.startTicks) * msPerTick);
            on.order = 2;
            on.isNoteOn = true;
            on.channel = channel;
            on.pitch = juce::jlimit (0, 127, note.pitch);
            on.velocity = juce::jlimit (1, 127, note.velocity);
            auditionEvents.push_back (on);

            AuditionEvent off = on;
            off.timeMs = on.timeMs + juce::jmax (10.0, static_cast<double> (note.durTicks) * msPerTick);
            off.order = 1;
            off.isNoteOn = false;
            auditionEvents.push_back (off);
        }
    }

    for (const auto& [channel, program] : programByChannel)
    {
        AuditionEvent programEvent;
        programEvent.timeMs = 0.0;
        programEvent.order = 0;
        programEvent.isProgram = true;
        programEvent.channel = channel;
        programEvent.program = program;
        auditionEvents.push_back (programEvent);
    }

    if (auditionEvents.empty())
    {
        updateStatus ("Nothing to audition yet - Generate or Open .mid first.", amber);
        return;
    }

    std::sort (auditionEvents.begin(), auditionEvents.end(),
               [] (const AuditionEvent& a, const AuditionEvent& b)
               {
                   if (a.timeMs != b.timeMs)
                       return a.timeMs < b.timeMs;
                   return a.order < b.order;
               });

    auditionEndMs = auditionEvents.back().timeMs;
    auditionCursor = 0;
    auditionPausedMs = 0.0;
    auditionStartMs = juce::Time::getMillisecondCounterHiRes();
    auditioning = true;
    model().auditionPlaying = true;
    playButton.setButtonText ("Pause");
    startTimer (10);
    repaint();
}

void MidiMasterAudioProcessorEditor::stopAudition()
{
    if (auditioning)
    {
        stopTimer();
        auditioning = false;
    }
    audioProcessor.enqueueWorkerAllNotesOff();
    model().auditionPlaying = false;
    playButton.setButtonText ("Play");
    repaint();
}

void MidiMasterAudioProcessorEditor::seekAudition (double fraction)
{
    if (auditionEvents.empty())
        startAudition();
    if (auditionEvents.empty())
        return;

    const double targetMs = juce::jlimit (0.0, auditionEndMs, fraction * auditionEndMs);
    auditionCursor = static_cast<size_t> (std::lower_bound (
        auditionEvents.begin(), auditionEvents.end(), targetMs,
        [] (const AuditionEvent& event, double time) { return event.timeMs < time; }) - auditionEvents.begin());
    audioProcessor.enqueueWorkerAllNotesOff();
    if (auditioning)
    {
        auditionStartMs = juce::Time::getMillisecondCounterHiRes() - targetMs;
        auditionPausedMs = 0.0;
    }
    else
    {
        auditionPausedMs = targetMs;
    }
    repaint();
}

void MidiMasterAudioProcessorEditor::dispatchAuditionEvent (const AuditionEvent& event)
{
    if (event.isProgram)
        audioProcessor.enqueueWorkerProgramChange (event.channel, event.program, 0);
    else
        audioProcessor.enqueueWorkerMidiNote (event.channel, event.pitch, event.isNoteOn ? event.velocity : 0,
                                              event.isNoteOn, 0);
}

void MidiMasterAudioProcessorEditor::timerCallback()
{
    if (! auditioning)
        return;

    const double elapsed = juce::Time::getMillisecondCounterHiRes() - auditionStartMs;
    while (auditionCursor < auditionEvents.size()
           && auditionEvents[auditionCursor].timeMs <= elapsed + 12.0)
    {
        if (audioProcessor.getPendingWorkerMidiCount() > 900)
            return;
        dispatchAuditionEvent (auditionEvents[auditionCursor]);
        ++auditionCursor;
    }

    if (auditionCursor >= auditionEvents.size() && elapsed > auditionEndMs + 250.0)
    {
        auditionPausedMs = 0.0;
        auditionCursor = 0;
        stopAudition();
    }
}

juce::Rectangle<int> MidiMasterAudioProcessorEditor::topHeaderBounds()       { return { 0, 0, 1120, 56 }; }
juce::Rectangle<int> MidiMasterAudioProcessorEditor::chordRulerBounds()      { return { 0, 56, 1120, 68 }; }
juce::Rectangle<int> MidiMasterAudioProcessorEditor::matrixBounds()          { return { 0, 124, 1120, 508 }; }
juce::Rectangle<int> MidiMasterAudioProcessorEditor::bottomDockBounds()      { return { 0, 632, 1120, 88 }; }
juce::Colour MidiMasterAudioProcessorEditor::lockColour()                    { return teal; }
juce::Colour MidiMasterAudioProcessorEditor::infillColour()                  { return amber; }
juce::Colour MidiMasterAudioProcessorEditor::expressionColour()              { return purple; }

void MidiMasterAudioProcessorEditor::paint (juce::Graphics& g)
{
    renderedNoteRects = 0;
    renderedBendPoints = 0;
    renderedSustainEvents = 0;

    g.fillAll (background);
    const auto bounds = getLocalBounds();
    const auto header = topHeaderBounds().withWidth (bounds.getWidth());
    const auto ruler = chordRulerBounds().withWidth (bounds.getWidth());
    const auto matrix = matrixBounds().withWidth (bounds.getWidth());
    const auto dock = bottomDockBounds().withWidth (bounds.getWidth());

    for (auto [area, colour] : { std::pair { header, panel }, std::pair { ruler, panel.withAlpha (0.78f) },
                                 std::pair { matrix, background }, std::pair { dock, panel } })
    {
        g.setColour (colour);
        g.fillRect (area);
        g.setColour (panelEdge);
        g.drawHorizontalLine (area.getBottom() - 1, 0.0f, static_cast<float> (bounds.getWidth()));
    }

    paintChordRuler (g, ruler);
    paintPianoRoll (g, matrix);
    paintSlotRows (g, matrix);
    paintVariantDock (g, dock);

    g.setColour (teal.withAlpha (0.22f));
    g.drawRoundedRectangle (juce::Rectangle<float> (10.0f, 132.0f, 1100.0f, 492.0f), 8.0f, 1.0f);
}

void MidiMasterAudioProcessorEditor::paintChordRuler (juce::Graphics& g, juce::Rectangle<int> area)
{
    const auto& arrangement = model();
    const int left = trackHeaderWidth();
    const int barCount = juce::jmax (1, arrangement.totalBars);
    const float barWidth = static_cast<float> (area.getWidth() - left) / static_cast<float> (barCount);

    g.setColour (juce::Colour (0xff94a3b8));
    g.setFont (juce::FontOptions (10.0f, juce::Font::bold));
    g.drawText ("DRAG BARS TO FILL", 20, area.getY() + 6, left - 30, 14, juce::Justification::centredLeft);
    g.setFont (juce::FontOptions (9.5f));
    g.setColour (juce::Colour (0xffcbd5e1));
    const int maskStart = juce::jlimit (0, barCount - 1, arrangement.getMaskStart());
    const int maskEnd = juce::jlimit (maskStart, barCount, arrangement.getMaskEnd());
    g.drawText (arrangement.getTimeSignature() + "  |  " + juce::String (barCount) + " bars  |  selected "
                    + juce::String (maskStart + 1) + "-" + juce::String (juce::jmin (barCount, maskEnd + 1)),
                20, area.getY() + 22, left - 30, 14, juce::Justification::centredLeft);

    const float maskX1 = static_cast<float> (left) + static_cast<float> (maskStart) * barWidth;
    const float maskX2 = static_cast<float> (left) + static_cast<float> (juce::jmin (barCount, maskEnd + 1)) * barWidth;
    g.setColour (amber.withAlpha (0.12f));
    g.fillRect (juce::Rectangle<float> (maskX1, static_cast<float> (area.getY() + 2),
                                         juce::jmax (2.0f, maskX2 - maskX1), static_cast<float> (area.getHeight() - 4)));
    drawDashedVertical (g, maskX1, static_cast<float> (area.getY() + 2), static_cast<float> (area.getBottom() - 2), amber);
    drawDashedVertical (g, maskX2, static_cast<float> (area.getY() + 2), static_cast<float> (area.getBottom() - 2), amber);

    const auto& raw = arrangement.getRawChords();
    const auto& normalized = arrangement.getNormalizedChords();
    const int stride = barWidth >= 30.0f ? 1 : juce::jmax (1, static_cast<int> (std::ceil (30.0f / juce::jmax (1.0f, barWidth))));
    g.setFont (juce::FontOptions (10.0f));
    for (int bar = 0; bar < barCount; bar += stride)
    {
        const float x = static_cast<float> (left) + static_cast<float> (bar) * barWidth;
        g.setColour (juce::Colour (0xff334155));
        g.drawVerticalLine (static_cast<int> (x), static_cast<float> (area.getY() + 2), static_cast<float> (area.getBottom() - 2));
        const auto text = chordDisplayText (bar < raw.size() ? raw[bar] : juce::String(),
                                            bar < normalized.size() ? normalized[bar] : juce::String());
        if (barWidth >= 24.0f)
        {
            g.setColour (bar >= maskStart && bar <= maskEnd ? juce::Colour (0xfffbbf24) : juce::Colour (0xff94a3b8));
            g.drawText (text, static_cast<int> (x + 2), area.getY() + 38,
                        static_cast<int> (barWidth) - 3, 18, juce::Justification::centredLeft, true);
        }
    }
}

void MidiMasterAudioProcessorEditor::paintSlotRows (juce::Graphics& g, juce::Rectangle<int> area)
{
    const auto& arrangement = model();
    const auto& slots = arrangement.getSlots();
    const int leftWidth = trackHeaderWidth();

    g.setColour (panel.withAlpha (0.55f));
    g.fillRect (juce::Rectangle<int> (0, area.getY(), leftWidth, area.getHeight()));
    g.setColour (panelEdge);
    g.drawVerticalLine (leftWidth - 1, static_cast<float> (area.getY()), static_cast<float> (area.getBottom()));

    const int top = area.getY() + 72;
    const int available = area.getBottom() - 12 - top;
    const int rowHeight = slots.empty() ? 25
                                        : juce::jlimit (22, 27, available / static_cast<int> (slots.size()));

    int y = top;
    for (const auto& slot : slots)
    {
        if (y + rowHeight > area.getBottom() - 6)
            break;
        const bool active = isTicked (slot);
        g.setColour (slot.slotIdx == arrangement.activeSlot ? juce::Colour (0xff16243a)
                                                            : (slot.slotIdx % 2 == 0 ? juce::Colour (0xff0f1a2b)
                                                                                     : juce::Colour (0xff0c1524)));
        g.fillRect (4, y, leftWidth - 10, rowHeight - 1);
        g.setColour (stateColour (slot.state).withAlpha (slot.isMuted() ? 0.35f : 0.95f));
        g.fillRect (4, y, 3, rowHeight - 1);
        if (active)
        {
            g.setColour (amber.withAlpha (0.10f));
            g.fillRect (12, y + 1, leftWidth - 22, rowHeight - 3);
        }
        y += rowHeight;
    }

    if (slots.empty())
    {
        g.setColour (mutedText);
        g.setFont (juce::FontOptions (11.0f));
        g.drawText ("Open a .mid file to list its instruments", 14, top + 10, leftWidth - 28, 40,
                    juce::Justification::topLeft, true);
    }
}

void MidiMasterAudioProcessorEditor::paintPianoRoll (juce::Graphics& g, juce::Rectangle<int> area)
{
    const auto& arrangement = model();
    const auto& slots = arrangement.getSlots();
    const int x0 = trackHeaderWidth();
    const int x1 = area.getWidth() - 8;
    const int y0 = area.getY() + 16;
    const int y1 = area.getBottom() - 24;
    if (x1 <= x0 || y1 <= y0)
        return;

    g.setColour (juce::Colour (0xff0d1626));
    g.fillRect (juce::Rectangle<int> (x0, area.getY(), x1 - x0, area.getHeight()));

    const int barCount = juce::jmax (1, arrangement.totalBars);
    const float barWidth = static_cast<float> (x1 - x0) / static_cast<float> (barCount);
    const int maskStart = juce::jlimit (0, barCount - 1, arrangement.getMaskStart());
    const int maskEnd = juce::jlimit (maskStart, barCount, arrangement.getMaskEnd());
    const float maskX1 = static_cast<float> (x0) + static_cast<float> (maskStart) * barWidth;
    const float maskX2 = static_cast<float> (x0) + static_cast<float> (juce::jmin (barCount, maskEnd + 1)) * barWidth;
    g.setColour (amber.withAlpha (0.07f));
    g.fillRect (juce::Rectangle<float> (maskX1, static_cast<float> (y0), juce::jmax (2.0f, maskX2 - maskX1),
                                         static_cast<float> (y1 - y0)));
    drawDashedVertical (g, maskX1, static_cast<float> (y0), static_cast<float> (y1), amber);
    drawDashedVertical (g, maskX2, static_cast<float> (y0), static_cast<float> (y1), amber);

    g.setColour (juce::Colour (0xff1e2b3f));
    for (int bar = 0; bar <= barCount; ++bar)
    {
        const auto x = static_cast<int> (static_cast<float> (x0) + static_cast<float> (bar) * barWidth);
        g.drawVerticalLine (x, static_cast<float> (y0), static_cast<float> (y1));
    }
    for (int line = 0; line <= 12; ++line)
        g.drawHorizontalLine (y0 + (y1 - y0) * line / 12, static_cast<float> (x0), static_cast<float> (x1));

    int minPitch = 127;
    int maxPitch = 0;
    for (const auto& slot : slots)
    {
        if (slot.isMuted())
            continue;
        for (const auto& note : slot.notes)
        {
            minPitch = juce::jmin (minPitch, note.pitch);
            maxPitch = juce::jmax (maxPitch, note.pitch);
        }
    }
    if (minPitch > maxPitch)
    {
        minPitch = 48;
        maxPitch = 84;
    }
    minPitch = juce::jmax (0, minPitch - 2);
    maxPitch = juce::jmin (127, maxPitch + 2);
    const int pitchSpan = juce::jmax (1, maxPitch - minPitch);
    const float rollHeight = static_cast<float> (y1 - y0);

    const int activeSlot = arrangement.activeSlot;
    const int barTicks = juce::jmax (1, arrangement.getBarTicks());

    const int totalNotes = arrangement.totalNoteCount();
    const int drawBudget = totalNotes > 1500 ? 600 : totalNotes;
    int drawnSoFar = 0;

    for (const auto& slot : slots)
    {
        if (slot.isMuted())
            continue;
        const bool active = slot.slotIdx == activeSlot;
        const int step = (totalNotes > 1500 && slot.notes.size() > 150) ? static_cast<int> (slot.notes.size() / 150) : 1;
        for (size_t ni = 0; ni < slot.notes.size() && drawnSoFar < drawBudget; ni += static_cast<size_t> (step))
        {
            const auto& note = slot.notes[ni];
            const float x = static_cast<float> (x0)
                            + static_cast<float> (note.startTicks) / static_cast<float> (barTicks) * barWidth;
            const float width = juce::jmax (2.0f, static_cast<float> (note.durTicks)
                                                     / static_cast<float> (barTicks) * barWidth);
            const float y = static_cast<float> (y1)
                            - (static_cast<float> (note.pitch - minPitch) / static_cast<float> (pitchSpan)) * rollHeight;
            g.setColour (teal.withAlpha (active ? 0.92f : 0.24f));
            g.fillRoundedRectangle (x, y - 1.5f, width, active ? 4.0f : 3.0f, 1.2f);
            if (active)
                ++renderedNoteRects;
            ++drawnSoFar;
        }
    }

    const auto* active = arrangement.findSlot (activeSlot);
    if (active != nullptr && ! active->isMuted())
    {
        const auto expression = expressionColour();
        for (const auto& bend : active->pitchBends)
        {
            const float x = static_cast<float> (x0)
                            + static_cast<float> (bend.timeTicks) / static_cast<float> (barTicks) * barWidth;
            const float y = static_cast<float> (y1 - 14)
                            - (static_cast<float> (bend.value) / 8192.0f) * 10.0f;
            g.setColour (expression);
            g.fillEllipse (x - 2.0f, y - 2.0f, 4.0f, 4.0f);
            ++renderedBendPoints;
        }
        for (const auto& sustain : active->sustains)
        {
            const float x = static_cast<float> (x0)
                            + static_cast<float> (sustain.timeTicks) / static_cast<float> (barTicks) * barWidth;
            g.setColour (expression.withAlpha (0.85f));
            g.fillRoundedRectangle (x, static_cast<float> (y1 - 6), juce::jmax (4.0f, barWidth * 0.15f), 2.5f, 1.0f);
            ++renderedSustainEvents;
        }
    }

    g.setColour (juce::Colour (0xff64748b));
    g.setFont (juce::FontOptions (9.5f));
    const juce::String summaryText = totalNotes > 1500
        ? "PIANO ROLL | " + juce::String (totalNotes) + " notes loaded"
        : (totalNotes > 0 ? "PIANO ROLL | " + juce::String (totalNotes) + " notes | bars "
                                + juce::String (maskStart + 1) + "-" + juce::String (juce::jmin (barCount, maskEnd + 1))
                          : "OPEN .MID TO START | selected bars will be filled");
    g.drawText (summaryText, x0 + 8, area.getY() + 1, 460, 13, juce::Justification::centredLeft);
}

void MidiMasterAudioProcessorEditor::paintVariantDock (juce::Graphics& g, juce::Rectangle<int> area)
{
    juce::ignoreUnused (area);
    const float x = 18.0f;
    const float width = static_cast<float> (getWidth() - 36);
    const float y = 650.0f;
    g.setColour (panelEdge);
    g.fillRoundedRectangle (x, y, width, 5.0f, 2.5f);
    const double totalMs = juce::jmax (1.0, auditionEndMs);
    const double positionMs = auditioning
        ? juce::Time::getMillisecondCounterHiRes() - auditionStartMs
        : auditionPausedMs;
    const float playhead = static_cast<float> (juce::jlimit (0.0, 1.0, positionMs / totalMs));
    g.setColour (teal);
    g.fillRoundedRectangle (x, y, width * playhead, 5.0f, 2.5f);
    g.setColour (juce::Colours::white);
    g.fillEllipse (x + width * playhead - 4.0f, y - 1.5f, 8.0f, 8.0f);
    if (! variants.empty())
    {
        const auto& variant = variants[static_cast<size_t> (juce::jlimit (0, static_cast<int> (variants.size()) - 1,
                                                                         juce::jmax (0, selectedVariant)))];
        g.setColour (juce::Colour (0xffcbd5e1));
        g.setFont (juce::FontOptions (9.5f));
        g.drawText ("variant notes: " + juce::String (variant.notes)
                        + " | temp " + juce::String (variant.temperature, 2),
                    900, 638, 200, 12, juce::Justification::centredRight);
    }
}

void MidiMasterAudioProcessorEditor::resized()
{
    titleLabel.setBounds (16, 8, 190, 40);
    importButton.setBounds (210, 12, 110, 32);
    soundFontButton.setBounds (328, 12, 200, 32);
    deviceBox.setBounds (534, 12, 114, 32);
    playButton.setBounds (656, 12, 60, 32);
    stopButton.setBounds (720, 12, 60, 32);
    statusLabel.setBounds (788, 12, 318, 32);

    tracksLabel.setBounds (16, 132, 270, 18);
    addInstrumentBox.setBounds (16, 154, 190, 26);
    addInstrumentButton.setBounds (210, 154, 64, 26);
    progressionLabel.setBounds (300, 146, 360, 16);
    progressionEditor.setBounds (300, 164, 520, 26);

    variantHintLabel.setBounds (16, 634, 700, 14);
    variantCountBox.setBounds (16, 660, 104, 28);
    generateButton.setBounds (126, 656, 102, 34);
    for (int i = 0; i < 6; ++i)
        variantButtons[i].setBounds (236 + i * 92, 656, 86, 34);
    acceptButton.setBounds (794, 656, 104, 34);
    exportMidiButton.setBounds (906, 656, 198, 34);

    layoutLayerRows();
}

void MidiMasterAudioProcessorEditor::mouseDown (const juce::MouseEvent& e)
{
    if (e.y >= 646 && e.y <= 655 && e.x >= 18 && e.x <= getWidth() - 18)
    {
        scrubDragging = true;
        seekAudition (static_cast<double> (e.x - 18) / static_cast<double> (getWidth() - 36));
        return;
    }
    const auto ruler = chordRulerBounds().withWidth (getWidth());
    const int left = trackHeaderWidth();
    if (ruler.contains (e.getPosition()) && e.x >= left)
    {
        const int barCount = juce::jmax (1, model().totalBars);
        const float barWidth = static_cast<float> (ruler.getWidth() - left) / static_cast<float> (barCount);
        const int bar = juce::jlimit (0, barCount - 1, static_cast<int> ((e.x - left) / juce::jmax (1.0f, barWidth)));
        dragAnchorBar = bar;
        ++generationRevision;
        model().setMaskSpan (bar, bar);
        updateStatus ("Selected bar " + juce::String (bar + 1) + " | drag to extend the range", amber);
        repaint();
    }
}

void MidiMasterAudioProcessorEditor::mouseDrag (const juce::MouseEvent& e)
{
    if (scrubDragging)
    {
        seekAudition (static_cast<double> (juce::jlimit (18, getWidth() - 18, e.x) - 18)
                      / static_cast<double> (getWidth() - 36));
        return;
    }
    const auto ruler = chordRulerBounds().withWidth (getWidth());
    const int left = trackHeaderWidth();
    if (e.y >= ruler.getY() && e.y <= ruler.getBottom() + 40 && e.x >= left)
    {
        const int barCount = juce::jmax (1, model().totalBars);
        const float barWidth = static_cast<float> (ruler.getWidth() - left) / static_cast<float> (barCount);
        const int bar = juce::jlimit (0, barCount - 1, static_cast<int> ((e.x - left) / juce::jmax (1.0f, barWidth)));
        const int bStart = juce::jmin (dragAnchorBar, bar);
        const int bEnd = juce::jmax (dragAnchorBar, bar);
        model().setMaskSpan (bStart, bEnd);
        updateStatus ("Selected bars " + juce::String (bStart + 1) + "-" + juce::String (bEnd + 1), amber);
        repaint();
    }
}

void MidiMasterAudioProcessorEditor::mouseUp (const juce::MouseEvent&)
{
    scrubDragging = false;
}
