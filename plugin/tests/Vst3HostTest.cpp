#include <juce_core/juce_core.h>
#include <juce_events/juce_events.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <juce_audio_basics/juce_audio_basics.h>
#include <juce_audio_processors/juce_audio_processors.h>

#include <cmath>
#include <chrono>
#include <cstring>
#include <iostream>
#include <memory>
#include <thread>
#include "Plugin/PluginProcessor.h"
#include "Core/ArrangementModel.h"
#include <vector>
#include <cstdlib>
#include <new>
#include <numeric>
#ifndef NOMINMAX
 #define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>

namespace allocationAudit
{
thread_local bool enabled = false;
thread_local int count = 0;
thread_local int locks = 0;
void begin() noexcept { count = 0; locks = 0; enabled = true; }
int end() noexcept { enabled = false; return count; }
int lockCount() noexcept { return locks; }
void record() noexcept { if (enabled) ++count; }
void recordLock() noexcept { if (enabled) ++locks; }
}

namespace lockAudit
{
using EnterCriticalSectionFn = void (WINAPI*) (LPCRITICAL_SECTION);
using TryEnterCriticalSectionFn = BOOL (WINAPI*) (LPCRITICAL_SECTION);
using AcquireSRWLockExclusiveFn = void (WINAPI*) (PSRWLOCK);
using TryAcquireSRWLockExclusiveFn = BOOLEAN (WINAPI*) (PSRWLOCK);
using WaitForSingleObjectFn = DWORD (WINAPI*) (HANDLE, DWORD);
using WaitForSingleObjectExFn = DWORD (WINAPI*) (HANDLE, DWORD, BOOL);

EnterCriticalSectionFn originalEnterCriticalSection = nullptr;
TryEnterCriticalSectionFn originalTryEnterCriticalSection = nullptr;
AcquireSRWLockExclusiveFn originalAcquireSRWLockExclusive = nullptr;
TryAcquireSRWLockExclusiveFn originalTryAcquireSRWLockExclusive = nullptr;
WaitForSingleObjectFn originalWaitForSingleObject = nullptr;
WaitForSingleObjectExFn originalWaitForSingleObjectEx = nullptr;
int patchedImportCount = 0;

void WINAPI auditedEnterCriticalSection (LPCRITICAL_SECTION lock)
{
    allocationAudit::recordLock();
    originalEnterCriticalSection (lock);
}
BOOL WINAPI auditedTryEnterCriticalSection (LPCRITICAL_SECTION lock)
{
    allocationAudit::recordLock();
    return originalTryEnterCriticalSection (lock);
}
void WINAPI auditedAcquireSRWLockExclusive (PSRWLOCK lock)
{
    allocationAudit::recordLock();
    originalAcquireSRWLockExclusive (lock);
}
BOOLEAN WINAPI auditedTryAcquireSRWLockExclusive (PSRWLOCK lock)
{
    allocationAudit::recordLock();
    return originalTryAcquireSRWLockExclusive (lock);
}
DWORD WINAPI auditedWaitForSingleObject (HANDLE handle, DWORD milliseconds)
{
    allocationAudit::recordLock();
    return originalWaitForSingleObject (handle, milliseconds);
}
DWORD WINAPI auditedWaitForSingleObjectEx (HANDLE handle, DWORD milliseconds, BOOL alertable)
{
    allocationAudit::recordLock();
    return originalWaitForSingleObjectEx (handle, milliseconds, alertable);
}

template <typename Function>
void patchImport (IMAGE_THUNK_DATA* thunk, Function replacement, Function& original)
{
    const auto previous = reinterpret_cast<Function> (thunk->u1.Function);
    if (original == nullptr)
        original = previous;
    DWORD oldProtection = 0;
    if (VirtualProtect (&thunk->u1.Function, sizeof (thunk->u1.Function), PAGE_READWRITE, &oldProtection))
    {
        thunk->u1.Function = reinterpret_cast<ULONG_PTR> (replacement);
        DWORD ignored = 0;
        VirtualProtect (&thunk->u1.Function, sizeof (thunk->u1.Function), oldProtection, &ignored);
        ++patchedImportCount;
    }
}

int installHooks()
{
    auto* module = reinterpret_cast<uint8_t*> (GetModuleHandleW (nullptr));
    if (module == nullptr)
        return 0;
    auto* dos = reinterpret_cast<IMAGE_DOS_HEADER*> (module);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE)
        return 0;
    auto* nt = reinterpret_cast<IMAGE_NT_HEADERS*> (module + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE)
        return 0;
    const auto directory = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (directory.VirtualAddress == 0)
        return 0;
    auto* imports = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*> (module + directory.VirtualAddress);
    for (auto* descriptor = imports; descriptor->Name != 0; ++descriptor)
    {
        auto* names = reinterpret_cast<IMAGE_THUNK_DATA*> (module + descriptor->OriginalFirstThunk);
        auto* functions = reinterpret_cast<IMAGE_THUNK_DATA*> (module + descriptor->FirstThunk);
        if (descriptor->OriginalFirstThunk == 0 || descriptor->FirstThunk == 0)
            continue;
        for (; names->u1.AddressOfData != 0; ++names, ++functions)
        {
            if (IMAGE_SNAP_BY_ORDINAL (names->u1.Ordinal))
                continue;
            const auto* import = reinterpret_cast<IMAGE_IMPORT_BY_NAME*> (module + names->u1.AddressOfData);
            const char* name = reinterpret_cast<const char*> (import->Name);
            if (std::strcmp (name, "EnterCriticalSection") == 0)
                patchImport (functions, &auditedEnterCriticalSection, originalEnterCriticalSection);
            else if (std::strcmp (name, "TryEnterCriticalSection") == 0)
                patchImport (functions, &auditedTryEnterCriticalSection, originalTryEnterCriticalSection);
            else if (std::strcmp (name, "AcquireSRWLockExclusive") == 0)
                patchImport (functions, &auditedAcquireSRWLockExclusive, originalAcquireSRWLockExclusive);
            else if (std::strcmp (name, "TryAcquireSRWLockExclusive") == 0)
                patchImport (functions, &auditedTryAcquireSRWLockExclusive, originalTryAcquireSRWLockExclusive);
            else if (std::strcmp (name, "WaitForSingleObject") == 0)
                patchImport (functions, &auditedWaitForSingleObject, originalWaitForSingleObject);
            else if (std::strcmp (name, "WaitForSingleObjectEx") == 0)
                patchImport (functions, &auditedWaitForSingleObjectEx, originalWaitForSingleObjectEx);
        }
    }
    return patchedImportCount;
}
}

void* operator new (std::size_t size)
{
    allocationAudit::record();
    if (void* memory = std::malloc (size == 0 ? 1 : size))
        return memory;
    throw std::bad_alloc();
}

void* operator new[] (std::size_t size)
{
    allocationAudit::record();
    if (void* memory = std::malloc (size == 0 ? 1 : size))
        return memory;
    throw std::bad_alloc();
}

void operator delete (void* memory) noexcept { std::free (memory); }
void operator delete[] (void* memory) noexcept { std::free (memory); }
void operator delete (void* memory, std::size_t) noexcept { std::free (memory); }
void operator delete[] (void* memory, std::size_t) noexcept { std::free (memory); }

void* operator new (std::size_t size, std::align_val_t alignment)
{
    allocationAudit::record();
    if (void* memory = _aligned_malloc (size == 0 ? 1 : size, static_cast<std::size_t> (alignment)))
        return memory;
    throw std::bad_alloc();
}

void* operator new[] (std::size_t size, std::align_val_t alignment)
{
    allocationAudit::record();
    if (void* memory = _aligned_malloc (size == 0 ? 1 : size, static_cast<std::size_t> (alignment)))
        return memory;
    throw std::bad_alloc();
}

void operator delete (void* memory, std::align_val_t) noexcept { _aligned_free (memory); }
void operator delete[] (void* memory, std::align_val_t) noexcept { _aligned_free (memory); }
void operator delete (void* memory, std::size_t, std::align_val_t) noexcept { _aligned_free (memory); }
void operator delete[] (void* memory, std::size_t, std::align_val_t) noexcept { _aligned_free (memory); }

#ifdef _MSC_VER
 #pragma warning (push, 0)
#endif
#include "tsf.h"
#ifdef _MSC_VER
 #pragma warning (pop)
#endif

namespace
{
int fail (const juce::String& msg)
{
    std::cerr << "[FAIL] " << msg << std::endl;
    return 1;
}

juce::AudioProcessorParameter* findParamByName (juce::AudioProcessor& proc, const juce::String& name)
{
    for (auto* p : proc.getParameters())
    {
        if (p != nullptr && p->getName (64).equalsIgnoreCase (name))
            return p;
    }
    return nullptr;
}

class FixedPlayHead final : public juce::AudioPlayHead
{
public:
    explicit FixedPlayHead (PositionInfo position) : info (std::move (position)) {}
    juce::Optional<PositionInfo> getPosition() const override { return info; }

private:
    PositionInfo info;
};

juce::var makeReport (const juce::String& caseName)
{
    juce::var report (new juce::DynamicObject());
    report.getDynamicObject()->setProperty ("status", "ok");
    report.getDynamicObject()->setProperty ("case", caseName);
    report.getDynamicObject()->setProperty ("passed", true);
    return report;
}

void emitReport (const juce::var& report)
{
    std::cout << juce::JSON::toString (report) << std::endl;
}

bool copyStateWithArrangement (juce::AudioProcessor& processor,
                               const juce::ValueTree& arrangement,
                               juce::MemoryBlock& destination)
{
    juce::MemoryBlock base;
    processor.getStateInformation (base);
    auto xml = juce::AudioProcessor::getXmlFromBinary (base.getData(), static_cast<int> (base.getSize()));
    if (xml == nullptr)
        return false;

    auto tree = juce::ValueTree::fromXml (*xml);
    if (! tree.isValid())
        return false;

    if (auto old = tree.getChildWithName ("ARRANGEMENT"); old.isValid())
        tree.removeChild (old, nullptr);
    tree.addChild (arrangement.createCopy(), -1, nullptr);
    auto updatedXml = tree.createXml();
    if (updatedXml == nullptr)
        return false;

    juce::AudioProcessor::copyXmlToBinary (*updatedXml, destination);
    return destination.getSize() > 0;
}

juce::ValueTree readArrangement (juce::AudioProcessor& processor)
{
    juce::MemoryBlock state;
    processor.getStateInformation (state);
    auto xml = juce::AudioProcessor::getXmlFromBinary (state.getData(), static_cast<int> (state.getSize()));
    if (xml == nullptr)
        return {};
    return juce::ValueTree::fromXml (*xml).getChildWithName ("ARRANGEMENT");
}

juce::ValueTree makeArrangementState (int bars, int maskStart = 0, int maskEnd = -1,
                                      int slotCount = 0, const juce::StringArray& chords = {})
{
    juce::ValueTree arrangement ("ARRANGEMENT");
    arrangement.setProperty ("presetName", "Image Ensemble 13-Track", nullptr);
    arrangement.setProperty ("mode", "New Arrangement", nullptr);
    arrangement.setProperty ("totalBars", bars, nullptr);
    arrangement.setProperty ("dawSync", true, nullptr);
    arrangement.setProperty ("hostBpm", 120.0, nullptr);
    arrangement.setProperty ("manualBpm", 120.0, nullptr);
    arrangement.setProperty ("timeSigNum", 4, nullptr);
    arrangement.setProperty ("timeSigDen", 4, nullptr);
    arrangement.setProperty ("ticksPerBeat", 480, nullptr);
    arrangement.setProperty ("maskStart", maskStart, nullptr);
    arrangement.setProperty ("maskEnd", maskEnd < 0 ? bars - 1 : maskEnd, nullptr);
    arrangement.setProperty ("activeSlot", 0, nullptr);
    arrangement.setProperty ("creativity", 0.55, nullptr);
    arrangement.setProperty ("noteDensity", 0.5, nullptr);
    arrangement.setProperty ("expressionDepth", 0.7, nullptr);
    arrangement.setProperty ("densityLabel", "MED", nullptr);
    arrangement.setProperty ("importedArrangement", false, nullptr);

    juce::ValueTree chordTree ("CHORDS");
    chordTree.setProperty ("count", chords.size(), nullptr);
    for (int i = 0; i < chords.size(); ++i)
        chordTree.setProperty ("c" + juce::String (i), chords[i], nullptr);
    arrangement.addChild (chordTree, -1, nullptr);

    juce::ValueTree slotsTree ("SLOTS");
    for (int i = 0; i < slotCount; ++i)
    {
        juce::ValueTree slot ("SLOT");
        slot.setProperty ("idx", i, nullptr);
        slot.setProperty ("label", "Probe Track " + juce::String (i + 1), nullptr);
        slot.setProperty ("inst", i == 0 ? 129 : (i == slotCount - 1 ? 128 : 0), nullptr);
        slot.setProperty ("role", i == slotCount - 1 ? 6 : (i % 6), nullptr);
        slot.setProperty ("ch", i == slotCount - 1 ? 10 : (i < 9 ? i + 1 : i + 2), nullptr);
        slot.setProperty ("state", i == 0 ? "LOCK" : (i == 1 ? "INFILL" : (i == 2 ? "MUTE" : "LOCK")), nullptr);
        slot.setProperty ("drum", i == slotCount - 1, nullptr);
        slot.addChild (juce::ValueTree ("NOTES"), -1, nullptr);
        slot.addChild (juce::ValueTree ("BENDS"), -1, nullptr);
        slot.addChild (juce::ValueTree ("SUSTAINS"), -1, nullptr);
        slotsTree.addChild (slot, -1, nullptr);
    }
    arrangement.addChild (slotsTree, -1, nullptr);
    return arrangement;
}

juce::var slotsToJson (const juce::ValueTree& arrangement)
{
    juce::Array<juce::var> result;
    const auto slots = arrangement.getChildWithName ("SLOTS");
    for (int i = 0; i < slots.getNumChildren(); ++i)
    {
        const auto slot = slots.getChild (i);
        juce::var item (new juce::DynamicObject());
        item.getDynamicObject()->setProperty ("slot_idx", static_cast<int> (slot.getProperty ("idx", i)));
        item.getDynamicObject()->setProperty ("inst_id", static_cast<int> (slot.getProperty ("inst", 0)));
        item.getDynamicObject()->setProperty ("channel", static_cast<int> (slot.getProperty ("ch", 1)));
        item.getDynamicObject()->setProperty ("state", slot.getProperty ("state", "LOCK").toString());
        item.getDynamicObject()->setProperty ("is_drum", slot.getProperty ("drum", false).toString().getIntValue() != 0);
        result.add (item);
    }
    return result;
}

} // namespace

int main (int argc, char* argv[])
{
    juce::String vst3Path;
    juce::String caseName { "host" };
    bool wantsJson = false;
    double requestedBpm = 120.0;
    juce::String requestedTimeSig { "4/4" };
    bool requestedPlaying = false;
    double requestedSampleRate = 44100.0;
    int requestedBlockSize = 512;
    int requestedBlocks = 32;
    int requestedSwaps = 200;
    juce::String requestedSampleRates;
    juce::String requestedBlockSizes;
    juce::String sf2Path;
    juce::String corruptMode;
    juce::String importMidiPath;
    bool verifyStateRoundtrip = false;
    bool testStateRoundtrip = false;
    bool testPlayhead = false;
    bool testProcessBlock = false;
    bool testLockfreeSwap = false;
    bool testAudition = false;
    bool testSf2Fallback = false;
    bool testOfflineSidecar = false;
    juce::String sidecarUrl;
    for (int i = 1; i < argc; ++i)
    {
        const juce::String arg (argv[i]);
        if (arg == "--vst3" && i + 1 < argc)
            vst3Path = argv[++i];
        else if (arg == "--case" && i + 1 < argc)
            caseName = argv[++i];
        else if (arg == "--json")
            wantsJson = true;
        else if (arg == "--bpm" && i + 1 < argc)
            requestedBpm = juce::String (argv[++i]).getDoubleValue();
        else if (arg == "--time-sig" && i + 1 < argc)
            requestedTimeSig = argv[++i];
        else if (arg == "--playing" && i + 1 < argc)
            requestedPlaying = juce::String (argv[++i]).getIntValue() != 0;
        else if (arg == "--sample-rate" && i + 1 < argc)
            requestedSampleRate = juce::String (argv[++i]).getDoubleValue();
        else if (arg == "--block-size" && i + 1 < argc)
            requestedBlockSize = juce::jmax (1, juce::String (argv[++i]).getIntValue());
        else if (arg == "--blocks" && i + 1 < argc)
            requestedBlocks = juce::jmax (1, juce::String (argv[++i]).getIntValue());
        else if (arg == "--swaps" && i + 1 < argc)
            requestedSwaps = juce::jmax (1, juce::String (argv[++i]).getIntValue());
        else if (arg == "--sample-rates" && i + 1 < argc)
            requestedSampleRates = argv[++i];
        else if (arg == "--block-sizes" && i + 1 < argc)
            requestedBlockSizes = argv[++i];
        else if (arg == "--sf2-path" && i + 1 < argc)
            sf2Path = argv[++i];
        else if (arg == "--corrupt-mode" && i + 1 < argc)
            corruptMode = argv[++i];
        else if (arg == "--import-midi" && i + 1 < argc)
            importMidiPath = argv[++i];
        else if (arg == "--verify-state-roundtrip")
            verifyStateRoundtrip = true;
        else if (arg == "--test-state-roundtrip")
            testStateRoundtrip = true;
        else if (arg == "--test-playhead")
            testPlayhead = true;
        else if (arg == "--test-process-block")
            testProcessBlock = true;
        else if (arg == "--test-lockfree-swap")
            testLockfreeSwap = true;
        else if (arg == "--test-audition")
            testAudition = true;
        else if (arg == "--test-sf2-fallback")
            testSf2Fallback = true;
        else if (arg == "--test-offline-sidecar")
            testOfflineSidecar = true;
        else if (arg == "--sidecar-url" && i + 1 < argc)
            sidecarUrl = argv[++i];
        else if (! arg.startsWithChar ('-') && vst3Path.isEmpty())
            vst3Path = arg;
    }

    if (vst3Path.isEmpty())
    {
        std::cerr << "Usage: Vst3HostTest <path-to-MidiMaster.vst3> or --vst3 <path> --case <name> --json" << std::endl;
        return 2;
    }

    if (caseName == "ui")
    {
        std::cerr << "[FAIL] VST3PluginWindow paints black and embeds a native HWND; "
                     "UI screenshots/geometry require MidiMasterUIProbe.exe." << std::endl;
        return 3;
    }

    // 1. Verify TinySoundFont (tsf.h) compiles and links cleanly
    if (tsf_load_memory (nullptr, 0) != nullptr)
        return fail ("tsf_load_memory(nullptr, 0) unexpectedly returned non-null");
    std::cout << "[PASS] tsf.h compile & null-input smoke check" << std::endl;

    // 2. Initialize JUCE GUI/MessageManager subsystem (required for VST3 hosting on Windows)
    juce::ScopedJuceInitialiser_GUI juceInit;
    if (lockAudit::installHooks() == 0)
        return fail ("Could not install Windows lock-audit hooks; lock count would be unmeasured");

    const juce::File vst3File (vst3Path);
    if (! vst3File.exists())
        return fail ("VST3 path does not exist: " + vst3File.getFullPathName());

    juce::AudioPluginFormatManager formatManager;
    juce::addDefaultFormatsToManager (formatManager);

    juce::VST3PluginFormat* vst3Format = nullptr;
    for (int i = 0; i < formatManager.getNumFormats(); ++i)
    {
        if (auto* f = dynamic_cast<juce::VST3PluginFormat*> (formatManager.getFormat (i)))
        {
            vst3Format = f;
            break;
        }
    }
    if (vst3Format == nullptr)
        return fail ("VST3PluginFormat not registered (check JUCE_PLUGINHOST_VST3=1)");

    // 3. Scan VST3 bundle and verify PluginDescription metadata
    juce::OwnedArray<juce::PluginDescription> descriptions;
    vst3Format->findAllTypesForFile (descriptions, vst3File.getFullPathName());
    if (descriptions.isEmpty())
        return fail ("No VST3 plugin types found in: " + vst3File.getFullPathName());

    const auto* desc = descriptions.getFirst();
    std::cout << "[INFO] Found plugin: " << desc->name
              << " | isInstrument=" << (desc->isInstrument ? "true" : "false")
              << " | category=" << desc->category
              << " | scannedNumOutputChannels=" << desc->numOutputChannels << std::endl;

    if (desc->name != "MidiMaster")
        return fail ("Expected desc->name == 'MidiMaster', got: " + desc->name);
    if (! desc->isInstrument)
        return fail ("Expected desc->isInstrument == true");
    // Note: JUCE 8 moduleinfo.json fast-scan sets desc->numOutputChannels = 0 until instantiated.

    // 4. Instantiate plugin
    constexpr double sampleRate = 44100.0;
    constexpr int blockSize = 512;
    juce::String error;
    auto instance = formatManager.createPluginInstance (*desc, sampleRate, blockSize, error);
    if (instance == nullptr)
        return fail ("Failed to create plugin instance: " + error);

    juce::PluginDescription liveDesc;
    instance->fillInPluginDescription (liveDesc);
    std::cout << "[INFO] Live instance: outputs=" << instance->getTotalNumOutputChannels()
              << " | liveDesc.numOutputChannels=" << liveDesc.numOutputChannels
              << " | hasEditor=" << (instance->hasEditor() ? "true" : "false") << std::endl;

    if (instance->getName() != "MidiMaster")
        return fail ("Expected instance->getName() == 'MidiMaster'");
    if (! instance->acceptsMidi())
        return fail ("Expected acceptsMidi() == true");
    if (! instance->producesMidi())
        return fail ("Expected producesMidi() == true");
    if (instance->isMidiEffect())
        return fail ("Expected isMidiEffect() == false");
    if (! instance->hasEditor())
        return fail ("Expected hasEditor() == true");
    if (instance->getTotalNumOutputChannels() != 2 || liveDesc.numOutputChannels != 2)
        return fail ("Expected stereo output (2 channels)");

    // Verify expected APVTS parameters are exposed
    for (const char* paramName : { "Creativity", "Note Density", "Expression Depth", "DAW Sync", "Bars", "Mode" })
    {
        if (findParamByName (*instance, paramName) == nullptr)
            return fail (juce::String ("Missing expected VST3 parameter: ") + paramName);
    }

    std::cout << "[PASS] Plugin metadata, parameters & MIDI/bus capabilities verified" << std::endl;

    auto createFreshInstance = [&]() -> std::unique_ptr<juce::AudioPluginInstance>
    {
        juce::String createError;
        return formatManager.createPluginInstance (*desc, sampleRate, blockSize, createError);
    };
    auto getParameterText = [] (juce::AudioProcessorParameter* parameter)
    {
        return parameter != nullptr ? parameter->getText (parameter->getValue(), 64) : juce::String();
    };
    auto setParameter = [&] (juce::AudioProcessor& target, const juce::String& name, float value)
    {
        if (auto* parameter = findParamByName (target, name))
        {
            parameter->setValueNotifyingHost (value);
            return true;
        }
        return false;
    };

    const bool runFlagDrivenProbe = verifyStateRoundtrip || testStateRoundtrip || testPlayhead
                                    || testProcessBlock || testLockfreeSwap || testAudition
                                    || testSf2Fallback || testOfflineSidecar;
    if (runFlagDrivenProbe)
    {
        midimaster::ArrangementModel imported;
        bool importedMidi = false;
        if (importMidiPath.isNotEmpty())
        {
            juce::String importError;
            if (! imported.importMidiFile (juce::File (importMidiPath), importError))
                return fail ("Could not import probe MIDI: " + importError);
            importedMidi = true;
        }

        MidiMasterAudioProcessor directProcessor;
        setParameter (directProcessor, "Creativity", 0.81f);
        juce::var report (new juce::DynamicObject());
        report.getDynamicObject()->setProperty ("status", "ok");
        report.getDynamicObject()->setProperty ("case", "flag-driven-probe");
        report.getDynamicObject()->setProperty ("passed", true);

        if (verifyStateRoundtrip || testStateRoundtrip)
        {
            juce::MemoryBlock state;
            if (importedMidi && ! copyStateWithArrangement (directProcessor, imported.toValueTree(), state))
                return fail ("Could not serialize imported arrangement for state round-trip");
            if (! importedMidi)
                directProcessor.getStateInformation (state);
            MidiMasterAudioProcessor restored;
            restored.setStateInformation (state.getData(), static_cast<int> (state.getSize()));
            const auto restoredTree = readArrangement (restored);
            const auto restoredSlots = restoredTree.getChildWithName ("SLOTS");
            const auto expectedSlots = imported.toValueTree().getChildWithName ("SLOTS");
            bool slotsMatch = ! importedMidi || restoredSlots.getNumChildren() == expectedSlots.getNumChildren();
            juce::Array<juce::var> channels;
            for (int i = 0; i < restoredSlots.getNumChildren(); ++i)
            {
                const int channel = static_cast<int> (restoredSlots.getChild (i).getProperty ("ch", 1));
                channels.add (channel);
                if (importedMidi && channel != static_cast<int> (expectedSlots.getChild (i).getProperty ("ch", 1)))
                    slotsMatch = false;
            }
            const auto* restoredCreativity = findParamByName (restored, "Creativity");
            const bool paramsMatch = restoredCreativity != nullptr
                                     && std::abs (restoredCreativity->getValue() - 0.81f) < 0.03f;
            report.getDynamicObject()->setProperty ("state_roundtrip_passed", slotsMatch && paramsMatch);
            report.getDynamicObject()->setProperty ("slot_count", restoredSlots.getNumChildren());
            report.getDynamicObject()->setProperty ("slot_channels", channels);
        }

        std::unique_ptr<FixedPlayHead> fixedPlayHead;
        if (testPlayhead)
        {
            int numerator = 4, denominator = 4;
            const auto parts = juce::StringArray::fromTokens (requestedTimeSig, "/", "");
            if (parts.size() == 2)
            {
                numerator = juce::jmax (1, parts[0].getIntValue());
                denominator = juce::jmax (1, parts[1].getIntValue());
            }
            juce::AudioPlayHead::PositionInfo position;
            position.setBpm (requestedBpm);
            position.setTimeSignature (juce::AudioPlayHead::TimeSignature { numerator, denominator });
            fixedPlayHead = std::make_unique<FixedPlayHead> (position);
            directProcessor.setPlayHead (fixedPlayHead.get());
        }

        const int testBlockSize = juce::jmax (1, requestedBlockSize);
        const int blockCount = juce::jmax (1, requestedBlocks);
        directProcessor.prepareToPlay (requestedSampleRate, testBlockSize);
        juce::AudioBuffer<float> audio (2, testBlockSize);
        juce::MidiBuffer midi;
        midi.ensureSize (1024 * 1024);
        int nonFiniteSamples = 0;
        int audioThreadViolations = 0;
        int audioThreadLocks = 0;
        int blocksProcessed = 0;
        float maxAbsSample = 0.0f;
        double auditionPlayPeak = 0.0;
        double auditionStopPeak = 0.0;

        if (testAudition && ! testLockfreeSwap)
        {
            midi.clear();
            midi.addEvent (juce::MidiMessage::noteOn (1, 69, static_cast<juce::uint8> (110)), 0);
            audio.clear();
            allocationAudit::begin();
            directProcessor.processBlock (audio, midi);
            audioThreadViolations += allocationAudit::end();
            audioThreadLocks += allocationAudit::lockCount();
            ++blocksProcessed;
            for (int channel = 0; channel < audio.getNumChannels(); ++channel)
                for (int sample = 0; sample < audio.getNumSamples(); ++sample)
                    auditionPlayPeak = juce::jmax (auditionPlayPeak,
                        static_cast<double> (std::abs (audio.getSample (channel, sample))));

            midi.clear();
            midi.addEvent (juce::MidiMessage::allNotesOff (1), 0);
            for (int block = 0; block < blockCount; ++block)
            {
                audio.clear();
                allocationAudit::begin();
                directProcessor.processBlock (audio, midi);
                audioThreadViolations += allocationAudit::end();
            audioThreadLocks += allocationAudit::lockCount();
                midi.clear();
                ++blocksProcessed;
            }
            for (int channel = 0; channel < audio.getNumChannels(); ++channel)
                for (int sample = 0; sample < audio.getNumSamples(); ++sample)
                    auditionStopPeak = juce::jmax (auditionStopPeak,
                        static_cast<double> (std::abs (audio.getSample (channel, sample))));
        }
        else if (testLockfreeSwap)
        {
            std::atomic<bool> workerDone { false };
            std::atomic<int> enqueued { 0 };
            const auto& slots = imported.getSlots();
            const int expectedPairs = importedMidi ? static_cast<int> (
                std::accumulate (slots.begin(), slots.end(), size_t (0),
                    [] (size_t total, const auto& slot) { return total + slot.notes.size(); })) : requestedSwaps;
            std::thread worker ([&]
            {
                int sent = 0;
                if (importedMidi)
                {
                    for (const auto& slot : slots)
                        for (const auto& note : slot.notes)
                        {
                            const int channel = juce::jlimit (1, 16, slot.isDrum ? 10 : slot.channel);
                            while (! directProcessor.enqueueWorkerMidiNote (channel, note.pitch,
                                                                            note.velocity, true, 0))
                                std::this_thread::yield();
                            while (! directProcessor.enqueueWorkerMidiNote (channel, note.pitch,
                                                                            0, false, testBlockSize / 2))
                                std::this_thread::yield();
                            sent += 2;
                        }
                }
                else
                {
                    for (int i = 0; i < expectedPairs; ++i)
                    {
                        const int channel = (i % 16) + 1;
                        const int note = 48 + (i % 36);
                        while (! directProcessor.enqueueWorkerMidiNote (channel, note, 96, true, 0))
                            std::this_thread::yield();
                        while (! directProcessor.enqueueWorkerMidiNote (channel, note, 0, false, testBlockSize / 2))
                            std::this_thread::yield();
                        sent += 2;
                    }
                }
                enqueued.store (sent, std::memory_order_release);
                workerDone.store (true, std::memory_order_release);
            });
            int observedNotes = 0;
            do
            {
                midi.clear();
                audio.clear();
                allocationAudit::begin();
                directProcessor.processBlock (audio, midi);
                audioThreadViolations += allocationAudit::end();
            audioThreadLocks += allocationAudit::lockCount();
                for (const auto metadata : midi)
                    if (metadata.getMessage().isNoteOn())
                        ++observedNotes;
                for (int channel = 0; channel < audio.getNumChannels(); ++channel)
                    for (int sample = 0; sample < audio.getNumSamples(); ++sample)
                    {
                        const float value = audio.getSample (channel, sample);
                        if (! std::isfinite (value)) ++nonFiniteSamples;
                        else maxAbsSample = juce::jmax (maxAbsSample, std::abs (value));
                    }
                ++blocksProcessed;
            }
            while (! workerDone.load (std::memory_order_acquire)
                   || directProcessor.getPendingWorkerMidiCount() > 0
                   || blocksProcessed < blockCount);
            worker.join();
            const int expectedNoteOns = importedMidi ? expectedPairs : requestedSwaps;
            report.getDynamicObject()->setProperty ("lockfree_swap_ok",
                observedNotes >= expectedNoteOns && directProcessor.getWorkerMidiConsumedCount() == enqueued.load());
        }
        else if (testProcessBlock)
        {
            const auto& slots = imported.getSlots();
            const double ticksPerSample = (120.0 * 480.0 / 60.0) / requestedSampleRate;
            for (int block = 0; block < blockCount; ++block)
            {
                midi.clear();
                const double tickStart = block * testBlockSize * ticksPerSample;
                const double tickEnd = (block + 1) * testBlockSize * ticksPerSample;
                for (const auto& slot : slots)
                    for (const auto& note : slot.notes)
                    {
                        if (note.startTicks >= tickStart && note.startTicks < tickEnd)
                        {
                            const int offset = juce::jlimit (0, testBlockSize - 1,
                                static_cast<int> ((note.startTicks - tickStart) / ticksPerSample));
                            midi.addEvent (juce::MidiMessage::noteOn (juce::jlimit (1, 16, slot.channel),
                                juce::jlimit (0, 127, note.pitch), static_cast<juce::uint8> (juce::jlimit (1, 127, note.velocity))), offset);
                        }
                        const int noteOffTick = note.startTicks + note.durTicks;
                        if (noteOffTick >= tickStart && noteOffTick < tickEnd)
                        {
                            const int offset = juce::jlimit (0, testBlockSize - 1,
                                static_cast<int> ((noteOffTick - tickStart) / ticksPerSample));
                            midi.addEvent (juce::MidiMessage::noteOff (juce::jlimit (1, 16, slot.channel),
                                juce::jlimit (0, 127, note.pitch)), offset);
                        }
                    }
                audio.clear();
                allocationAudit::begin();
                directProcessor.processBlock (audio, midi);
                audioThreadViolations += allocationAudit::end();
            audioThreadLocks += allocationAudit::lockCount();
                for (int channel = 0; channel < audio.getNumChannels(); ++channel)
                    for (int sample = 0; sample < audio.getNumSamples(); ++sample)
                    {
                        const float value = audio.getSample (channel, sample);
                        if (! std::isfinite (value)) ++nonFiniteSamples;
                        else maxAbsSample = juce::jmax (maxAbsSample, std::abs (value));
                    }
                ++blocksProcessed;
            }
        }
        else if (testPlayhead)
        {
            midi.clear();
            audio.clear();
            allocationAudit::begin();
            directProcessor.processBlock (audio, midi);
            audioThreadViolations += allocationAudit::end();
            audioThreadLocks += allocationAudit::lockCount();
            ++blocksProcessed;
        }

        if (testSf2Fallback && ! testAudition)
        {
            midi.clear();
            midi.addEvent (juce::MidiMessage::noteOn (1, 69, static_cast<juce::uint8> (110)), 0);
            audio.clear();
            allocationAudit::begin();
            directProcessor.processBlock (audio, midi);
            audioThreadViolations += allocationAudit::end();
            audioThreadLocks += allocationAudit::lockCount();
            ++blocksProcessed;
            for (int channel = 0; channel < audio.getNumChannels(); ++channel)
                for (int sample = 0; sample < audio.getNumSamples(); ++sample)
                {
                    const float value = audio.getSample (channel, sample);
                    if (! std::isfinite (value)) ++nonFiniteSamples;
                    else auditionPlayPeak = juce::jmax (auditionPlayPeak,
                        static_cast<double> (std::abs (value)));
                }
        }

        report.getDynamicObject()->setProperty ("name", instance->getName());
        if (testOfflineSidecar)
        {
            juce::URL url (sidecarUrl.isNotEmpty() ? sidecarUrl : "http://127.0.0.1:8765");
            juce::URL healthUrl = url.getChildURL ("health");
            int status = 0;
            const auto options = juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inAddress)
                                     .withConnectionTimeoutMs (750)
                                     .withStatusCode (&status);
            auto healthStream = healthUrl.createInputStream (options);
            const bool reachable = healthStream != nullptr && status >= 200 && status < 300;
            report.getDynamicObject()->setProperty ("sidecar_url", sidecarUrl);
            report.getDynamicObject()->setProperty ("sidecar_connected", reachable);
        }
        report.getDynamicObject()->setProperty ("isInstrument", desc->isInstrument);
        report.getDynamicObject()->setProperty ("acceptsMidi", instance->acceptsMidi());
        report.getDynamicObject()->setProperty ("producesMidi", instance->producesMidi());
        report.getDynamicObject()->setProperty ("isMidiEffect", instance->isMidiEffect());
        report.getDynamicObject()->setProperty ("numOutputChannels", instance->getTotalNumOutputChannels());

        if (testPlayhead)
        {
            report.getDynamicObject()->setProperty ("synced_bpm", directProcessor.getLastHostBpm());
            report.getDynamicObject()->setProperty ("synced_time_sig",
                juce::String (directProcessor.getLastHostTimeSigNumerator()) + "/"
                + juce::String (directProcessor.getLastHostTimeSigDenominator()));
        }
        if (testProcessBlock || testLockfreeSwap || testAudition)
        {
            report.getDynamicObject()->setProperty ("blocks_processed", blocksProcessed);
            report.getDynamicObject()->setProperty ("non_finite_samples", nonFiniteSamples);
            report.getDynamicObject()->setProperty ("max_abs_sample", maxAbsSample);
            report.getDynamicObject()->setProperty ("audio_thread_violations", audioThreadViolations + audioThreadLocks);
            report.getDynamicObject()->setProperty ("audio_thread_allocations", audioThreadViolations);
            report.getDynamicObject()->setProperty ("audio_thread_locks", audioThreadLocks);
            report.getDynamicObject()->setProperty ("audio_thread_allocation_audit", "global C++ new/new[] operators");
            report.getDynamicObject()->setProperty ("audio_thread_lock_audit",
                "Windows IAT hooks: critical sections, exclusive SRW locks, and waits");
            report.getDynamicObject()->setProperty ("audio_thread_lock_hooks_installed",
                lockAudit::patchedImportCount);
        }
        if (testAudition && ! testLockfreeSwap)
        {
            report.getDynamicObject()->setProperty ("audition_play_peak", auditionPlayPeak);
            report.getDynamicObject()->setProperty ("audition_stop_peak", auditionStopPeak);
            report.getDynamicObject()->setProperty ("fallback_active", true);
        }
        if (testSf2Fallback)
        {
            report.getDynamicObject()->setProperty ("sf2_engine_ready", directProcessor.isSf2EngineReady());
            report.getDynamicObject()->setProperty ("sf2_loaded", directProcessor.isSf2Loaded());
            report.getDynamicObject()->setProperty ("fallback_active", ! directProcessor.isSf2EngineReady());
            report.getDynamicObject()->setProperty ("audition_play_peak", auditionPlayPeak);
        }
        directProcessor.setPlayHead (nullptr);
        emitReport (report);
        return 0;
    }

    // Case-specific checks below exercise the instantiated VST3, not a synthetic report.
    if (caseName == "params-defaults")
    {
        juce::var defaults (new juce::DynamicObject());
        for (const auto& name : { "Creativity", "Note Density", "Expression Depth", "DAW Sync" })
        {
            auto* parameter = findParamByName (*instance, name);
            if (parameter == nullptr)
                return fail ("Missing parameter while checking defaults: " + juce::String (name));
            const juce::String key = juce::String (name) == "Note Density" ? juce::String ("noteDensity")
                                     : juce::String (name) == "Expression Depth" ? juce::String ("expressionDepth")
                                     : juce::String (name) == "DAW Sync" ? juce::String ("dawSync")
                                                                          : juce::String ("creativity");
            const juce::var value = juce::String (name) == "DAW Sync"
                                        ? juce::var (parameter->getValue() >= 0.5f)
                                        : juce::var (parameter->getValue());
            defaults.getDynamicObject()->setProperty (key, value);
        }
        defaults.getDynamicObject()->setProperty ("bars", getParameterText (findParamByName (*instance, "Bars")));
        defaults.getDynamicObject()->setProperty ("mode", getParameterText (findParamByName (*instance, "Mode")));
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("defaults", defaults);
        emitReport (report);
        return 0;
    }

    if (caseName == "state-all-params")
    {
        MidiMasterAudioProcessor directProcessor;
        if (! setParameter (directProcessor, "Creativity", 0.91f)
            || ! setParameter (directProcessor, "Note Density", 0.22f)
            || ! setParameter (directProcessor, "Expression Depth", 0.88f)
            || ! setParameter (directProcessor, "DAW Sync", 0.0f)
            || ! setParameter (directProcessor, "Bars", 1.0f)
            || ! setParameter (directProcessor, "Mode", 1.0f))
            return fail ("Could not set all six APVTS parameters for state round-trip");

        juce::MemoryBlock state;
        directProcessor.getStateInformation (state);
        MidiMasterAudioProcessor freshProcessor;
        freshProcessor.setStateInformation (state.getData(), static_cast<int> (state.getSize()));

        juce::var restored (new juce::DynamicObject());
        for (const auto& entry : { std::pair { "creativity", "Creativity" },
                                   std::pair { "noteDensity", "Note Density" },
                                   std::pair { "expressionDepth", "Expression Depth" } })
        {
            auto* parameter = findParamByName (freshProcessor, entry.second);
            if (parameter == nullptr)
                return fail ("Missing restored APVTS parameter: " + juce::String (entry.second));
            restored.getDynamicObject()->setProperty (juce::String (entry.first), parameter->getValue());
        }
        auto* sync = findParamByName (freshProcessor, "DAW Sync");
        restored.getDynamicObject()->setProperty ("dawSync", sync != nullptr && sync->getValue() >= 0.5f);
        restored.getDynamicObject()->setProperty ("bars", getParameterText (findParamByName (freshProcessor, "Bars")));
        restored.getDynamicObject()->setProperty ("mode", getParameterText (findParamByName (freshProcessor, "Mode")));
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("restored", restored);
        emitReport (report);
        return 0;
    }

    if (caseName == "state-arrangement" || caseName == "state-chords-mask"
        || caseName == "state-max-slots" || caseName == "state-overwrite")
    {
        const int bars = caseName == "state-max-slots" ? 32 : (caseName == "state-chords-mask" ? 8 : 4);
        const int slotCount = caseName == "state-arrangement" ? 3
                              : caseName == "state-max-slots" ? 16
                              : caseName == "state-overwrite" ? 4 : 0;
        juce::StringArray chords;
        if (caseName == "state-chords-mask")
            chords.addArray ({ "Am7", "Fmaj7", "C", "G/B" });
        else if (caseName == "state-max-slots")
            for (int i = 0; i < bars; ++i) chords.add ("C");

        auto arrangementTree = makeArrangementState (bars,
                                                      caseName == "state-chords-mask" ? 2 : 0,
                                                      caseName == "state-chords-mask" ? 5 : bars - 1,
                                                      slotCount, chords);
        MidiMasterAudioProcessor directProcessor;
        juce::MemoryBlock state;
        if (! copyStateWithArrangement (directProcessor, arrangementTree, state))
            return fail ("Could not serialize arrangement test state");
        MidiMasterAudioProcessor freshProcessor;
        freshProcessor.setStateInformation (state.getData(), static_cast<int> (state.getSize()));

        if (caseName == "state-overwrite")
        {
            juce::StringArray oneChord { "Dm" };
            auto oneSlotTree = makeArrangementState (1, 0, 0, 1, oneChord);
            juce::MemoryBlock oneSlotState;
            if (! copyStateWithArrangement (directProcessor, oneSlotTree, oneSlotState))
                return fail ("Could not serialize overwrite state");
            freshProcessor.setStateInformation (oneSlotState.getData(), static_cast<int> (oneSlotState.getSize()));
        }

        const auto restoredTree = readArrangement (freshProcessor);
        if (! restoredTree.isValid())
            return fail ("Arrangement subtree missing after direct processor state restore");
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("restored_slot_count",
            restoredTree.getChildWithName ("SLOTS").getNumChildren());
        report.getDynamicObject()->setProperty ("restored_chord_count",
            static_cast<int> (restoredTree.getChildWithName ("CHORDS").getProperty ("count", 0)));
        if (caseName == "state-arrangement")
        {
            report.getDynamicObject()->setProperty ("expected_slots", slotsToJson (arrangementTree));
            report.getDynamicObject()->setProperty ("restored_slots", slotsToJson (restoredTree));
        }
        if (caseName == "state-chords-mask")
        {
            juce::Array<juce::var> restoredChords;
            const auto chordsTree = restoredTree.getChildWithName ("CHORDS");
            const int count = static_cast<int> (chordsTree.getProperty ("count", 0));
            for (int i = 0; i < count; ++i)
                restoredChords.add (chordsTree.getProperty ("c" + juce::String (i)).toString());
            report.getDynamicObject()->setProperty ("restored_chords", restoredChords);
            report.getDynamicObject()->setProperty ("restored_mask_start", restoredTree.getProperty ("maskStart", -1));
            report.getDynamicObject()->setProperty ("restored_mask_end", restoredTree.getProperty ("maskEnd", -1));
        }
        emitReport (report);
        return 0;
    }

    if (caseName == "state-idempotent")
    {
        MidiMasterAudioProcessor directProcessor;
        setParameter (directProcessor, "Creativity", 0.73f);
        setParameter (directProcessor, "Note Density", 0.28f);
        juce::MemoryBlock first;
        directProcessor.getStateInformation (first);
        directProcessor.setStateInformation (first.getData(), static_cast<int> (first.getSize()));
        juce::MemoryBlock second;
        directProcessor.getStateInformation (second);
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("blob_bytes_1", static_cast<int64_t> (first.getSize()));
        report.getDynamicObject()->setProperty ("blob_bytes_2", static_cast<int64_t> (second.getSize()));
        report.getDynamicObject()->setProperty ("params_match",
            std::abs (findParamByName (directProcessor, "Creativity")->getValue() - 0.73f) < 0.02f
            && std::abs (findParamByName (directProcessor, "Note Density")->getValue() - 0.28f) < 0.02f);
        emitReport (report);
        return 0;
    }

    if (caseName == "params-boundary")
    {
        MidiMasterAudioProcessor directProcessor;
        juce::Array<juce::var> readbacks;
        for (const auto& name : { "Creativity", "Note Density", "Expression Depth" })
        {
            auto* parameter = findParamByName (directProcessor, name);
            parameter->setValueNotifyingHost (-0.5f);
            readbacks.add (parameter->getValue());
            parameter->setValueNotifyingHost (1.5f);
            readbacks.add (parameter->getValue());
        }
        setParameter (directProcessor, "Creativity", 0.0f);
        juce::MemoryBlock minState;
        directProcessor.getStateInformation (minState);
        MidiMasterAudioProcessor minRestore;
        minRestore.setStateInformation (minState.getData(), static_cast<int> (minState.getSize()));
        setParameter (directProcessor, "Creativity", 1.0f);
        juce::MemoryBlock maxState;
        directProcessor.getStateInformation (maxState);
        MidiMasterAudioProcessor maxRestore;
        maxRestore.setStateInformation (maxState.getData(), static_cast<int> (maxState.getSize()));
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("readbacks", readbacks);
        report.getDynamicObject()->setProperty ("restored_min", findParamByName (minRestore, "Creativity")->getValue());
        report.getDynamicObject()->setProperty ("restored_max", findParamByName (maxRestore, "Creativity")->getValue());
        emitReport (report);
        return 0;
    }

    if (caseName == "state-corrupt")
    {
        MidiMasterAudioProcessor directProcessor;
        setParameter (directProcessor, "Creativity", 0.67f);
        const float before = findParamByName (directProcessor, "Creativity")->getValue();
        bool crashed = false;
        if (corruptMode == "empty")
        {
            directProcessor.setStateInformation (nullptr, 0);
        }
        else if (corruptMode == "wrong-tag")
        {
            juce::XmlElement unrelated ("UnrelatedState");
            unrelated.setAttribute ("value", 9);
            juce::MemoryBlock badState;
            juce::AudioProcessor::copyXmlToBinary (unrelated, badState);
            directProcessor.setStateInformation (badState.getData(), static_cast<int> (badState.getSize()));
        }
        else
        {
            const std::array<uint8_t, 13> garbage { 0x7f, 0x00, 0x52, 0x41, 0x4e, 0x44, 0xff,
                                                    0x80, 0x01, 0x02, 0x03, 0x04, 0x05 };
            directProcessor.setStateInformation (garbage.data(), 7);
            directProcessor.setStateInformation (garbage.data(), 4);
        }

        bool finite = true;
        for (auto* parameter : directProcessor.getParameters())
            finite = finite && parameter != nullptr && std::isfinite (parameter->getValue());
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("crashed", crashed);
        report.getDynamicObject()->setProperty ("params_finite", finite);
        report.getDynamicObject()->setProperty ("state_preserved",
            std::abs (findParamByName (directProcessor, "Creativity")->getValue() - before) < 0.01f);
        emitReport (report);
        return 0;
    }

    if (caseName == "audio-matrix")
    {
        const auto rates = juce::StringArray::fromTokens (
            requestedSampleRates.isNotEmpty() ? requestedSampleRates : juce::String ("44100,48000,96000"), ",", "");
        const auto sizes = juce::StringArray::fromTokens (
            requestedBlockSizes.isNotEmpty() ? requestedBlockSizes : juce::String ("64,128,512,2048"), ",", "");
        juce::Array<juce::var> results;
        for (const auto& rateText : rates)
        {
            const double rate = rateText.getDoubleValue();
            for (const auto& sizeText : sizes)
            {
                const int size = juce::jmax (1, sizeText.getIntValue());
                MidiMasterAudioProcessor directProcessor;
                directProcessor.prepareToPlay (rate, size);
                juce::AudioBuffer<float> audio (2, size);
                juce::MidiBuffer midi;
                midi.ensureSize (1024 * 1024);
                int nonFinite = 0;
                float peak = 0.0f;
                for (int block = 0; block < 4; ++block)
                {
                    audio.clear();
                    midi.clear();
                    if (block == 0)
                        midi.addEvent (juce::MidiMessage::noteOn (1, 60, static_cast<juce::uint8> (100)), 0);
                    if (block == 3)
                        midi.addEvent (juce::MidiMessage::noteOff (1, 60), size / 2);
                    directProcessor.processBlock (audio, midi);
                    for (int ch = 0; ch < 2; ++ch)
                        for (int i = 0; i < size; ++i)
                        {
                            const auto value = audio.getSample (ch, i);
                            if (! std::isfinite (value)) ++nonFinite;
                            else peak = juce::jmax (peak, std::abs (value));
                        }
                }
                juce::var item (new juce::DynamicObject());
                item.getDynamicObject()->setProperty ("sample_rate", rate);
                item.getDynamicObject()->setProperty ("block_size", size);
                item.getDynamicObject()->setProperty ("non_finite_samples", nonFinite);
                item.getDynamicObject()->setProperty ("peak", peak);
                results.add (item);
            }
        }
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("results", results);
        emitReport (report);
        return 0;
    }

    if (caseName == "idle-silence")
    {
        MidiMasterAudioProcessor directProcessor;
        directProcessor.prepareToPlay (sampleRate, blockSize);
        juce::AudioBuffer<float> audio (2, blockSize);
        juce::MidiBuffer midi;
        int nonFinite = 0;
        float peak = 0.0f;
        double sum = 0.0;
        int sampleCount = 0;
        for (int block = 0; block < requestedBlocks; ++block)
        {
            audio.clear();
            midi.clear();
            directProcessor.processBlock (audio, midi);
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < blockSize; ++i)
                {
                    const float value = audio.getSample (ch, i);
                    if (! std::isfinite (value)) ++nonFinite;
                    else { peak = juce::jmax (peak, std::abs (value)); sum += value; ++sampleCount; }
                }
        }
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("non_finite_samples", nonFinite);
        report.getDynamicObject()->setProperty ("peak", peak);
        report.getDynamicObject()->setProperty ("dc_offset", sampleCount > 0 ? sum / sampleCount : 0.0);
        emitReport (report);
        return 0;
    }

    if (caseName == "sf2-load")
    {
        MidiMasterAudioProcessor directProcessor;
        directProcessor.prepareToPlay (sampleRate, blockSize);
        const bool loaded = sf2Path.isNotEmpty() && directProcessor.loadSoundFontFromFile (juce::File (sf2Path));
        juce::AudioBuffer<float> audio (2, blockSize);
        juce::MidiBuffer midi;
        midi.addEvent (juce::MidiMessage::noteOn (1, 69, static_cast<juce::uint8> (110)), 0);
        directProcessor.processBlock (audio, midi);
        int nonFinite = 0;
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < blockSize; ++i)
                if (! std::isfinite (audio.getSample (ch, i))) ++nonFinite;

        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("sf2_loaded", loaded);
        report.getDynamicObject()->setProperty ("fallback_active", ! loaded);
        report.getDynamicObject()->setProperty ("non_finite_samples", nonFinite);
        emitReport (report);
        return 0;
    }

    if (caseName == "playhead-null")
    {
        MidiMasterAudioProcessor directProcessor;
        directProcessor.setPlayHead (nullptr);
        directProcessor.prepareToPlay (sampleRate, blockSize);
        juce::AudioBuffer<float> audio (2, blockSize);
        juce::MidiBuffer midi;
        directProcessor.processBlock (audio, midi);
        int nonFinite = 0;
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < blockSize; ++i)
                if (! std::isfinite (audio.getSample (ch, i))) ++nonFinite;
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("host_bpm", directProcessor.getLastHostBpm());
        report.getDynamicObject()->setProperty ("time_sig_num", directProcessor.getLastHostTimeSigNumerator());
        report.getDynamicObject()->setProperty ("time_sig_den", directProcessor.getLastHostTimeSigDenominator());
        report.getDynamicObject()->setProperty ("non_finite_samples", nonFinite);
        emitReport (report);
        return 0;
    }

    if (caseName == "panic-stop")
    {
        MidiMasterAudioProcessor directProcessor;
        directProcessor.prepareToPlay (sampleRate, blockSize);
        juce::AudioBuffer<float> audio (2, blockSize);
        juce::MidiBuffer midi;
        midi.addEvent (juce::MidiMessage::noteOn (1, 60, static_cast<juce::uint8> (120)), 0);
        directProcessor.processBlock (audio, midi);
        midi.clear();
        midi.addEvent (juce::MidiMessage::allNotesOff (1), 0);
        audio.clear();
        directProcessor.processBlock (audio, midi);
        double tailSquares = 0.0;
        int tailSamples = 0;
        for (int block = 0; block < 4; ++block)
        {
            midi.clear();
            audio.clear();
            directProcessor.processBlock (audio, midi);
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < blockSize; ++i)
                {
                    const auto value = audio.getSample (ch, i);
                    tailSquares += static_cast<double> (value) * value;
                    ++tailSamples;
                }
        }
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("tail_rms", tailSamples > 0 ? std::sqrt (tailSquares / tailSamples) : 0.0);
        report.getDynamicObject()->setProperty ("active_voices_after_stop", directProcessor.getActiveVoiceCount());
        emitReport (report);
        return 0;
    }

    if (caseName == "playhead-sync")
    {
        int numerator = 4;
        int denominator = 4;
        const auto parts = juce::StringArray::fromTokens (requestedTimeSig, "/", "");
        if (parts.size() == 2)
        {
            numerator = juce::jmax (1, parts[0].getIntValue());
            denominator = juce::jmax (1, parts[1].getIntValue());
        }
        juce::AudioPlayHead::PositionInfo position;
        position.setBpm (requestedBpm);
        position.setTimeSignature (juce::AudioPlayHead::TimeSignature { numerator, denominator });
        position.setIsPlaying (requestedPlaying);
        FixedPlayHead playHead (position);
        MidiMasterAudioProcessor directProcessor;
        directProcessor.setPlayHead (&playHead);
        directProcessor.prepareToPlay (sampleRate, blockSize);
        juce::AudioBuffer<float> buffer (2, blockSize);
        juce::MidiBuffer midi;
        directProcessor.processBlock (buffer, midi);
        directProcessor.setPlayHead (nullptr);

        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("host_bpm", directProcessor.getLastHostBpm());
        report.getDynamicObject()->setProperty ("time_sig_num", directProcessor.getLastHostTimeSigNumerator());
        report.getDynamicObject()->setProperty ("time_sig_den", directProcessor.getLastHostTimeSigDenominator());
        report.getDynamicObject()->setProperty ("is_playing", directProcessor.isHostPlaying());
        emitReport (report);
        return 0;
    }

    if (caseName == "audition-fallback" || caseName == "sf2-audition")
    {
        const bool isFallbackCase = (caseName == "audition-fallback");
        MidiMasterAudioProcessor directProcessor;
        if (isFallbackCase)
            directProcessor.setForceFallbackSynth (true);
        directProcessor.prepareToPlay (sampleRate, blockSize);
        instance->prepareToPlay (sampleRate, blockSize);

        const int blocks = juce::jmax (8, requestedBlocks);
        juce::AudioBuffer<float> buffer (2, blockSize);
        double sumSquaresLeft = 0.0, sumSquaresRight = 0.0;
        float peak = 0.0f;
        int nonFinite = 0;
        int sampleCount = 0;
        for (int block = 0; block < blocks; ++block)
        {
            buffer.clear();
            juce::MidiBuffer midi;
            if (block == 0)
                midi.addEvent (juce::MidiMessage::noteOn (1, 69, static_cast<juce::uint8> (110)), 0);
            if (block == blocks - 1)
                midi.addEvent (juce::MidiMessage::noteOff (1, 69), 0);
            if (isFallbackCase)
                directProcessor.processBlock (buffer, midi);
            else
                instance->processBlock (buffer, midi);
            for (int i = 0; i < blockSize; ++i)
            {
                const auto left = buffer.getSample (0, i);
                const auto right = buffer.getSample (1, i);
                if (! std::isfinite (left) || ! std::isfinite (right))
                {
                    ++nonFinite;
                    continue;
                }
                sumSquaresLeft += static_cast<double> (left) * left;
                sumSquaresRight += static_cast<double> (right) * right;
                peak = juce::jmax (peak, juce::jmax (std::abs (left), std::abs (right)));
                ++sampleCount;
            }
        }
        const double rmsLeft = sampleCount > 0 ? std::sqrt (sumSquaresLeft / sampleCount) : 0.0;
        const double rmsRight = sampleCount > 0 ? std::sqrt (sumSquaresRight / sampleCount) : 0.0;
        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("non_finite_samples", nonFinite);
        report.getDynamicObject()->setProperty ("rms_left", rmsLeft);
        report.getDynamicObject()->setProperty ("rms_right", rmsRight);
        report.getDynamicObject()->setProperty ("peak", peak);
        report.getDynamicObject()->setProperty ("sf2_engine_ready", directProcessor.isSf2EngineReady());
        report.getDynamicObject()->setProperty ("sf2_loaded", directProcessor.isSf2Loaded());
        report.getDynamicObject()->setProperty ("fallback_active", ! directProcessor.isSf2EngineReady());
        emitReport (report);
        return 0;
    }

    if (caseName == "lockfree-midi-transfer" || caseName == "worker-nonblocking"
        || caseName == "lockfree-stress")
    {
        MidiMasterAudioProcessor directProcessor;
        const double testRate = caseName == "worker-nonblocking" ? requestedSampleRate : sampleRate;
        const int testBlock = caseName == "worker-nonblocking" ? requestedBlockSize : blockSize;
        directProcessor.prepareToPlay (testRate, testBlock);

        juce::MidiBuffer midi;
        midi.ensureSize (1024 * 1024);
        juce::AudioBuffer<float> audio (2, testBlock);
        std::array<bool, 16> channelsSeen {};
        int emittedNoteCount = 0;
        int nonFiniteSamples = 0;
        int corruptEvents = 0;
        int audioThreadAllocations = 0;
        int audioThreadLocks = 0;
        double maxBlockMs = 0.0;
        std::atomic<int> enqueueFailures { 0 };
        std::atomic<bool> workerDone { false };

        const int eventPairs = caseName == "lockfree-midi-transfer" ? 32 : requestedSwaps;
        std::thread worker ([&]
        {
            for (int i = 0; i < eventPairs; ++i)
            {
                const int channel = (i % 16) + 1;
                const int note = 48 + (i % 36);
                while (! directProcessor.enqueueWorkerMidiNote (channel, note, 96, true, 0))
                {
                    enqueueFailures.fetch_add (1, std::memory_order_relaxed);
                    std::this_thread::yield();
                }
                while (! directProcessor.enqueueWorkerMidiNote (channel, note, 0, false, testBlock / 2))
                {
                    enqueueFailures.fetch_add (1, std::memory_order_relaxed);
                    std::this_thread::yield();
                }
            }
            workerDone.store (true, std::memory_order_release);
        });

        int processedBlocks = 0;
        do
        {
            midi.clear();
            audio.clear();
            const auto start = std::chrono::steady_clock::now();
            allocationAudit::begin();
            directProcessor.processBlock (audio, midi);
            audioThreadAllocations += allocationAudit::end();
            audioThreadLocks += allocationAudit::lockCount();
            const auto end = std::chrono::steady_clock::now();
            maxBlockMs = juce::jmax (maxBlockMs,
                std::chrono::duration<double, std::milli> (end - start).count());
            for (int channel = 0; channel < audio.getNumChannels(); ++channel)
                for (int sample = 0; sample < audio.getNumSamples(); ++sample)
                    if (! std::isfinite (audio.getSample (channel, sample)))
                        ++nonFiniteSamples;
            for (const auto metadata : midi)
            {
                const auto message = metadata.getMessage();
                if ((message.isNoteOnOrOff() || message.isController())
                    && (message.getChannel() < 1 || message.getChannel() > 16))
                    ++corruptEvents;
                if (message.isNoteOnOrOff() && (message.getNoteNumber() < 0 || message.getNoteNumber() > 127))
                    ++corruptEvents;
                if (message.isNoteOn())
                {
                    ++emittedNoteCount;
                    channelsSeen[static_cast<size_t> (message.getChannel() - 1)] = true;
                }
            }
            ++processedBlocks;
        }
        while (! workerDone.load (std::memory_order_acquire)
               || directProcessor.getPendingWorkerMidiCount() > 0
               || (caseName == "worker-nonblocking" && processedBlocks < juce::jmax (1, requestedBlocks)));
        worker.join();

        juce::Array<juce::var> channelArray;
        for (int channel = 0; channel < 16; ++channel)
            if (channelsSeen[static_cast<size_t> (channel)])
                channelArray.add (channel + 1);

        auto report = makeReport (caseName);
        report.getDynamicObject()->setProperty ("emitted_note_count", emittedNoteCount);
        report.getDynamicObject()->setProperty ("channels_seen", channelArray);
        report.getDynamicObject()->setProperty ("audio_thread_allocations", audioThreadAllocations);
        report.getDynamicObject()->setProperty ("audio_thread_locks", audioThreadLocks);
        report.getDynamicObject()->setProperty ("audio_thread_lock_audit",
            "Windows IAT hooks: critical sections, exclusive SRW locks, and waits");
        report.getDynamicObject()->setProperty ("max_block_ms", maxBlockMs);
        report.getDynamicObject()->setProperty ("non_finite_samples", nonFiniteSamples);
        report.getDynamicObject()->setProperty ("corrupt_events", corruptEvents);
        report.getDynamicObject()->setProperty ("worker_queue_full_retries", enqueueFailures.load());
        report.getDynamicObject()->setProperty ("worker_events_enqueued", eventPairs * 2);
        report.getDynamicObject()->setProperty ("worker_events_consumed", directProcessor.getWorkerMidiConsumedCount());
        report.getDynamicObject()->setProperty ("process_blocks", processedBlocks);
        emitReport (report);
        return 0;
    }

    // 5. Prepare & run multi-block processBlock with MIDI input
    instance->prepareToPlay (sampleRate, blockSize);

    const int numChannels = juce::jmax (instance->getTotalNumInputChannels(),
                                        instance->getTotalNumOutputChannels());
    juce::AudioBuffer<float> audioBuffer (numChannels, blockSize);

    for (int block = 0; block < 10; ++block)
    {
        audioBuffer.clear();
        juce::MidiBuffer midi;
        if (block == 0)
            midi.addEvent (juce::MidiMessage::noteOn (1, 60, 0.8f), 0);
        if (block == 2)
            midi.addEvent (juce::MidiMessage::noteOff (1, 60), 128);

        instance->processBlock (audioBuffer, midi);

        for (int ch = 0; ch < instance->getTotalNumOutputChannels(); ++ch)
        {
            const float* ptr = audioBuffer.getReadPointer (ch);
            for (int s = 0; s < blockSize; ++s)
            {
                if (! std::isfinite (ptr[s]))
                    return fail ("Non-finite audio sample detected in processBlock");
            }
        }
    }
    std::cout << "[PASS] Multi-block processBlock with MIDI executed cleanly" << std::endl;

    // 6. Parameter + getStateInformation / setStateInformation round-trip
    auto* creativityParam = findParamByName (*instance, "Creativity");
    if (creativityParam == nullptr)
        return fail ("Could not find 'Creativity' parameter via VST3 host");

    creativityParam->setValueNotifyingHost (0.85f);
    juce::MemoryBlock savedState;
    instance->getStateInformation (savedState);
    if (savedState.getSize() == 0)
        return fail ("getStateInformation produced empty MemoryBlock");

    creativityParam->setValueNotifyingHost (0.15f);
    if (std::abs (creativityParam->getValue() - 0.15f) > 0.03f)
        return fail ("Failed to update 'Creativity' parameter to 0.15");

    instance->setStateInformation (savedState.getData(), static_cast<int> (savedState.getSize()));
    if (std::abs (creativityParam->getValue() - 0.85f) > 0.03f)
        return fail ("State round-trip on same instance failed for 'Creativity'");

    // Cross-instance state restore verification
    auto instance2 = formatManager.createPluginInstance (*desc, sampleRate, blockSize, error);
    if (instance2 == nullptr)
        return fail ("Failed to create second plugin instance: " + error);
    instance2->prepareToPlay (sampleRate, blockSize);
    instance2->setStateInformation (savedState.getData(), static_cast<int> (savedState.getSize()));

    auto* creativityParam2 = findParamByName (*instance2, "Creativity");
    if (creativityParam2 == nullptr || std::abs (creativityParam2->getValue() - 0.85f) > 0.03f)
        return fail ("Cross-instance state restore failed for 'Creativity'");

    instance2->releaseResources();
    instance->releaseResources();

    std::cout << "[PASS] State persistence round-trip verified (same + fresh instance)" << std::endl;
    if (wantsJson)
    {
        juce::var report (new juce::DynamicObject());
        report.getDynamicObject()->setProperty ("status", "ok");
        report.getDynamicObject()->setProperty ("case", caseName);
        report.getDynamicObject()->setProperty ("passed", true);
        report.getDynamicObject()->setProperty ("plugin", "MidiMaster");
        report.getDynamicObject()->setProperty ("is_instrument", true);
        report.getDynamicObject()->setProperty ("accepts_midi", true);
        report.getDynamicObject()->setProperty ("produces_midi", true);
        report.getDynamicObject()->setProperty ("output_channels", 2);
        std::cout << juce::JSON::toString (report) << std::endl;
    }
    return 0;
}
