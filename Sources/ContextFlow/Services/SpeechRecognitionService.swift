// SpeechRecognitionService.swift
// ContextFlow — Real-time speech recognition using Apple Speech framework

import Foundation
import Speech
import AVFoundation
import Combine

/// Wraps AVAudioEngine + SFSpeechRecognizer for real-time, streaming transcription.
/// Uses on-device recognition where available to minimize latency.
@MainActor
public final class SpeechRecognitionService: ObservableObject {

    @Published public private(set) var transcript: String = ""
    @Published public private(set) var isListening: Bool = false
    @Published public private(set) var authorizationStatus: SFSpeechRecognizerAuthorizationStatus = .notDetermined
    @Published public private(set) var signalLevel: Float = 0   // for waveform UI

    private let recognizer: SFSpeechRecognizer?
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private let audioEngine = AVAudioEngine()

    private let transcriptSubject = PassthroughSubject<String, Never>()
    public var finalTranscriptPublisher: AnyPublisher<String, Never> {
        transcriptSubject.eraseToAnyPublisher()
    }

    public init(locale: Locale = .current) {
        self.recognizer = SFSpeechRecognizer(locale: locale)
        self.recognizer?.defaultTaskHint = .dictation
    }

    // MARK: - Authorization

    public func requestAuthorization() async -> Bool {
        let status = await withCheckedContinuation { cont in
            SFSpeechRecognizer.requestAuthorization { cont.resume(returning: $0) }
        }
        authorizationStatus = status
        return status == .authorized
    }

    // MARK: - Recording Lifecycle

    public func startListening() throws {
        guard let recognizer, recognizer.isAvailable else {
            throw SpeechError.recognizerUnavailable
        }
        guard authorizationStatus == .authorized else {
            throw SpeechError.notAuthorized
        }
        guard !audioEngine.isRunning else { return }

        transcript = ""
        recognitionRequest = SFSpeechAudioBufferRecognitionRequest()
        guard let request = recognitionRequest else { return }

        // Prefer on-device recognition (lower latency, privacy-preserving)
        request.requiresOnDeviceRecognition = recognizer.supportsOnDeviceRecognition
        request.shouldReportPartialResults = true

        let inputNode = audioEngine.inputNode
        let format = inputNode.outputFormat(forBus: 0)

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            self?.recognitionRequest?.append(buffer)
            // Compute signal level for UI waveform
            let channelData = buffer.floatChannelData?[0]
            let frames = buffer.frameLength
            if let data = channelData, frames > 0 {
                let rms = sqrt((0..<Int(frames)).map { pow(data[$0], 2) }.reduce(0, +) / Float(frames))
                Task { @MainActor [weak self] in self?.signalLevel = rms }
            }
        }

        audioEngine.prepare()
        try audioEngine.start()
        isListening = true

        recognitionTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
            guard let self else { return }
            if let result {
                Task { @MainActor in
                    self.transcript = result.bestTranscription.formattedString
                    if result.isFinal {
                        self.transcriptSubject.send(self.transcript)
                    }
                }
            }
            if error != nil || result?.isFinal == true {
                Task { @MainActor in self.stopListening() }
            }
        }
    }

    public func stopListening() {
        audioEngine.stop()
        audioEngine.inputNode.removeTap(onBus: 0)
        recognitionRequest?.endAudio()
        recognitionTask?.cancel()
        recognitionRequest = nil
        recognitionTask = nil
        isListening = false
        signalLevel = 0
    }
}

// MARK: - Errors

public enum SpeechError: LocalizedError {
    case recognizerUnavailable
    case notAuthorized
    case audioSessionFailed(Error)

    public var errorDescription: String? {
        switch self {
        case .recognizerUnavailable: return "Speech recognizer is not available."
        case .notAuthorized:         return "Speech recognition access was denied."
        case .audioSessionFailed(let e): return "Audio session failed: \(e.localizedDescription)"
        }
    }
}
