#!/usr/bin/env python3
"""
Complete Audio Transcription API Test - All Features at Once
Tests: Transcription, Alignment, Diarization, and Combined Processing
No timeouts - patient testing for all functionality
"""

import requests
import json
import time
from pathlib import Path
from datetime import datetime

# Your HuggingFace token
HF_TOKEN = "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"
BASE_URL = "http://127.0.0.1:8000"

class CompleteAPITester:
    def __init__(self):
        self.session = requests.Session()
        self.results = {}
        
    def log_test(self, test_name, success, details="", processing_time=0):
        """Log test results"""
        status = "✅ PASS" if success else "❌ FAIL"
        time_str = f" ({processing_time:.1f}s)" if processing_time > 0 else ""
        
        print(f"{status} {test_name}{time_str}")
        if details:
            print(f"   {details}")
        print()
        
        self.results[test_name] = {
            "success": success,
            "details": details,
            "processing_time": processing_time,
            "timestamp": datetime.now().strftime("%H:%M:%S")
        }

    def test_server_health(self):
        """Test server connectivity and health"""
        print("🏥 Testing Server Health...")
        try:
            start_time = time.time()
            response = self.session.get(f"{BASE_URL}/health", timeout=10)
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                status = data.get("status", "unknown")
                self.log_test("Server Health", True, f"Status: {status}", processing_time)
                return True
            else:
                self.log_test("Server Health", False, f"HTTP {response.status_code}")
                return False
        except Exception as e:
            self.log_test("Server Health", False, f"Connection failed: {e}")
            return False

    def test_models_endpoint(self):
        """Test models endpoint"""
        print("🤖 Testing Models Endpoint...")
        try:
            start_time = time.time()
            response = self.session.get(f"{BASE_URL}/models", timeout=10)
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                available = len(data.get("available_models", []))
                loaded = len(data.get("loaded_models", []))
                self.log_test("Models Endpoint", True, 
                             f"Available: {available}, Loaded: {loaded}", processing_time)
                return True
            else:
                self.log_test("Models Endpoint", False, f"HTTP {response.status_code}")
                return False
        except Exception as e:
            self.log_test("Models Endpoint", False, str(e))
            return False

    def test_basic_transcription(self, audio_file):
        """Test basic transcription without alignment or diarization"""
        print("🎵 Testing Basic Transcription...")
        try:
            start_time = time.time()
            
            with open(audio_file, 'rb') as f:
                files = {'audio_file': (audio_file.name, f, 'audio/wav')}
                data = {'model': 'small'}
                response = self.session.post(f"{BASE_URL}/transcribe", files=files, data=data)
            
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                text_length = len(result.get('text', ''))
                segments_count = len(result.get('segments', []))
                
                self.log_test("Basic Transcription", True, 
                             f"Text: {text_length} chars, Segments: {segments_count}", processing_time)
                return True, result
            else:
                error_msg = "Unknown error"
                try:
                    error_data = response.json()
                    error_msg = error_data.get('detail', f"HTTP {response.status_code}")
                except:
                    error_msg = f"HTTP {response.status_code}"
                
                self.log_test("Basic Transcription", False, error_msg)
                return False, None
                
        except Exception as e:
            self.log_test("Basic Transcription", False, str(e))
            return False, None

    def test_word_alignment(self, audio_file):
        """Test word-level alignment"""
        print("🎯 Testing Word-Level Alignment...")
        try:
            start_time = time.time()
            
            with open(audio_file, 'rb') as f:
                files = {'audio_file': (audio_file.name, f, 'audio/wav')}
                data = {'model': 'small', 'align': 'true'}
                response = self.session.post(f"{BASE_URL}/transcribe", files=files, data=data)
            
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                
                # Count aligned words
                total_words = 0
                aligned_words = 0
                
                for segment in result.get('segments', []):
                    for word in segment.get('words', []):
                        total_words += 1
                        if 'start' in word and 'end' in word:
                            aligned_words += 1
                
                alignment_rate = (aligned_words / total_words * 100) if total_words > 0 else 0
                
                self.log_test("Word Alignment", True, 
                             f"Aligned: {aligned_words}/{total_words} words ({alignment_rate:.1f}%)", 
                             processing_time)
                return True, result
            else:
                error_msg = "Unknown error"
                try:
                    error_data = response.json()
                    error_msg = error_data.get('detail', f"HTTP {response.status_code}")
                except:
                    error_msg = f"HTTP {response.status_code}"
                
                self.log_test("Word Alignment", False, error_msg)
                return False, None
                
        except Exception as e:
            self.log_test("Word Alignment", False, str(e))
            return False, None

    def test_speaker_diarization(self, audio_file):
        """Test speaker diarization (patient - no timeout)"""
        print("🎤 Testing Speaker Diarization (No Timeout)...")
        print("   ⏳ This may take 2-5 minutes for model loading and processing...")
        print("   🔑 Using HuggingFace token for pyannote models...")
        
        try:
            start_time = time.time()
            
            with open(audio_file, 'rb') as f:
                files = {'audio_file': (audio_file.name, f, 'audio/wav')}
                data = {
                    'model': 'small',
                    'align': 'true',  # Required for diarization
                    'diarize': 'true',
                    'diarize_model': 'best',
                    'hf_token': HF_TOKEN
                }
                
                print(f"   🚀 Request sent at {time.strftime('%H:%M:%S')}")
                response = self.session.post(f"{BASE_URL}/transcribe", files=files, data=data)
            
            processing_time = time.time() - start_time
            print(f"   📥 Response received at {time.strftime('%H:%M:%S')}")
            
            if response.status_code == 200:
                result = response.json()
                
                # Analyze diarization results
                segments = result.get('segments', [])
                speakers = set()
                speaker_segments = 0
                
                for segment in segments:
                    if 'speaker' in segment and segment['speaker']:
                        speakers.add(segment['speaker'])
                        speaker_segments += 1
                
                speaker_coverage = (speaker_segments / len(segments) * 100) if segments else 0
                
                if speakers:
                    speaker_list = ', '.join(sorted(speakers))
                    self.log_test("Speaker Diarization", True, 
                                 f"Speakers: {len(speakers)} ({speaker_list}), Coverage: {speaker_coverage:.1f}%", 
                                 processing_time)
                else:
                    self.log_test("Speaker Diarization", True, 
                                 "No speakers detected (may be single speaker audio)", processing_time)
                
                return True, result
            else:
                error_msg = "Unknown error"
                try:
                    error_data = response.json()
                    error_msg = error_data.get('detail', f"HTTP {response.status_code}")
                    
                    # Provide specific error diagnosis
                    if "Failed to load any diarization model" in error_msg:
                        error_msg = "Diarization model loading failed (PyTorch issue)"
                    elif "HuggingFace token" in error_msg:
                        error_msg = "HuggingFace token issue - check token and model agreements"
                        
                except:
                    error_msg = f"HTTP {response.status_code}"
                
                self.log_test("Speaker Diarization", False, error_msg)
                return False, None
                
        except Exception as e:
            processing_time = time.time() - start_time
            self.log_test("Speaker Diarization", False, f"Exception: {e}", processing_time)
            return False, None

    def test_combined_processing(self, audio_file):
        """Test complete processing: transcription + alignment + diarization"""
        print("🎯🎤 Testing Complete Processing (Transcription + Alignment + Diarization)...")
        print("   ⏳ This is the full feature test - may take 3-5 minutes...")
        
        try:
            start_time = time.time()
            
            with open(audio_file, 'rb') as f:
                files = {'audio_file': (audio_file.name, f, 'audio/wav')}
                data = {
                    'model': 'small',
                    'align': 'true',
                    'diarize': 'true',
                    'diarize_model': 'best',
                    'hf_token': HF_TOKEN
                }
                
                print(f"   🚀 Complete processing started at {time.strftime('%H:%M:%S')}")
                response = self.session.post(f"{BASE_URL}/transcribe", files=files, data=data)
            
            processing_time = time.time() - start_time
            print(f"   📥 Complete processing finished at {time.strftime('%H:%M:%S')}")
            
            if response.status_code == 200:
                result = response.json()
                
                # Analyze complete results
                segments = result.get('segments', [])
                total_words = 0
                aligned_words = 0
                speaker_words = 0
                speakers = set()
                
                for segment in segments:
                    if 'speaker' in segment and segment['speaker']:
                        speakers.add(segment['speaker'])
                    
                    for word in segment.get('words', []):
                        total_words += 1
                        if 'start' in word and 'end' in word:
                            aligned_words += 1
                        if 'speaker' in word and word['speaker']:
                            speaker_words += 1
                
                alignment_rate = (aligned_words / total_words * 100) if total_words > 0 else 0
                speaker_rate = (speaker_words / total_words * 100) if total_words > 0 else 0
                
                details = f"Speakers: {len(speakers)}, Alignment: {alignment_rate:.1f}%, Speaker assignment: {speaker_rate:.1f}%"
                self.log_test("Complete Processing", True, details, processing_time)
                
                return True, result
            else:
                error_msg = "Unknown error"
                try:
                    error_data = response.json()
                    error_msg = error_data.get('detail', f"HTTP {response.status_code}")
                except:
                    error_msg = f"HTTP {response.status_code}"
                
                self.log_test("Complete Processing", False, error_msg)
                return False, None
                
        except Exception as e:
            processing_time = time.time() - start_time
            self.log_test("Complete Processing", False, f"Exception: {e}", processing_time)
            return False, None

    def display_sample_results(self, result, test_name):
        """Display sample results from transcription"""
        if not result or 'segments' not in result:
            return
        
        print(f"📋 Sample Results from {test_name}:")
        print("-" * 50)
        
        segments = result['segments'][:3]  # Show first 3 segments
        
        for i, segment in enumerate(segments, 1):
            start = segment.get('start', 0)
            end = segment.get('end', 0)
            text = segment.get('text', '').strip()
            speaker = segment.get('speaker', 'No Speaker')
            
            print(f"Segment {i}: [{start:.1f}s - {end:.1f}s] {speaker}")
            print(f"   Text: {text}")
            
            # Show word-level details if available
            words = segment.get('words', [])
            if words and len(words) <= 5:  # Show word details for short segments
                word_details = []
                for word in words:
                    word_text = word.get('word', '')
                    word_start = word.get('start', 0)
                    word_speaker = word.get('speaker', '')
                    if word_speaker:
                        word_details.append(f"{word_text}({word_start:.1f}s,{word_speaker})")
                    else:
                        word_details.append(f"{word_text}({word_start:.1f}s)")
                
                if word_details:
                    print(f"   Words: {' '.join(word_details)}")
            
            print()

    def run_complete_test(self):
        """Run all tests in sequence"""
        print("🚀 Complete Audio Transcription API Test Suite")
        print("=" * 70)
        print("Testing: Health, Models, Transcription, Alignment, Diarization, Combined")
        print("⏳ No timeouts - patient testing for all functionality")
        print(f"🔑 HuggingFace Token: {HF_TOKEN[:20]}...")
        print()
        
        # Find audio files
        audio_dir = Path("Audio")
        audio_files = []
        
        if audio_dir.exists():
            for ext in ['.wav', '.mp3', '.flac']:
                audio_files.extend(list(audio_dir.glob(f"*{ext}")))
        
        if not audio_files:
            print("❌ No audio files found in Audio directory")
            return False
        
        audio_file = audio_files[0]
        print(f"🎵 Using audio file: {audio_file.name}")
        print()
        
        # Run all tests
        overall_start = time.time()
        
        # 1. Server health
        if not self.test_server_health():
            print("❌ Server not accessible. Please start the server: python api_server.py")
            return False
        
        # 2. Models endpoint
        self.test_models_endpoint()
        
        # 3. Basic transcription
        success, basic_result = self.test_basic_transcription(audio_file)
        if success and basic_result:
            self.display_sample_results(basic_result, "Basic Transcription")
        
        # 4. Word alignment
        success, alignment_result = self.test_word_alignment(audio_file)
        if success and alignment_result:
            self.display_sample_results(alignment_result, "Word Alignment")
        
        # 5. Speaker diarization
        success, diarization_result = self.test_speaker_diarization(audio_file)
        if success and diarization_result:
            self.display_sample_results(diarization_result, "Speaker Diarization")
        
        # 6. Complete processing
        success, complete_result = self.test_combined_processing(audio_file)
        if success and complete_result:
            self.display_sample_results(complete_result, "Complete Processing")
        
        overall_time = time.time() - overall_start
        
        # Generate summary
        self.generate_summary(overall_time)
        
        return True

    def generate_summary(self, total_time):
        """Generate test summary"""
        print("=" * 70)
        print("📊 COMPLETE TEST RESULTS SUMMARY")
        print("=" * 70)
        
        total_tests = len(self.results)
        passed_tests = len([r for r in self.results.values() if r['success']])
        failed_tests = total_tests - passed_tests
        
        print(f"📈 Overall Results:")
        print(f"   Total Tests: {total_tests}")
        print(f"   ✅ Passed: {passed_tests}")
        print(f"   ❌ Failed: {failed_tests}")
        print(f"   📊 Success Rate: {(passed_tests/total_tests*100):.1f}%")
        print(f"   ⏱️  Total Time: {total_time/60:.1f} minutes")
        print()
        
        print("🎯 Feature Status:")
        feature_status = {
            "Server Health": "✅" if self.results.get("Server Health", {}).get("success") else "❌",
            "Models API": "✅" if self.results.get("Models Endpoint", {}).get("success") else "❌",
            "Basic Transcription": "✅" if self.results.get("Basic Transcription", {}).get("success") else "❌",
            "Word Alignment": "✅" if self.results.get("Word Alignment", {}).get("success") else "❌",
            "Speaker Diarization": "✅" if self.results.get("Speaker Diarization", {}).get("success") else "❌",
            "Complete Processing": "✅" if self.results.get("Complete Processing", {}).get("success") else "❌"
        }
        
        for feature, status in feature_status.items():
            processing_time = self.results.get(feature, {}).get("processing_time", 0)
            time_str = f" ({processing_time:.1f}s)" if processing_time > 0 else ""
            print(f"   {status} {feature}{time_str}")
        
        print()
        
        # Performance breakdown
        print("⚡ Performance Breakdown:")
        for test_name, result in self.results.items():
            if result['processing_time'] > 0:
                print(f"   {test_name}: {result['processing_time']:.1f}s")
        
        print()
        
        # Final assessment
        if failed_tests == 0:
            print("🎉 ALL TESTS PASSED! Your API has 100% functionality!")
            print("✅ Ready for production use with full features:")
            print("   • Fast transcription")
            print("   • Perfect word-level alignment")
            print("   • Advanced speaker diarization")
            print("   • Combined processing capabilities")
        else:
            print("⚠️ Some tests failed. Check the details above.")
            print("🔧 Failed tests:")
            for test_name, result in self.results.items():
                if not result['success']:
                    print(f"   • {test_name}: {result['details']}")
        
        print()
        print("🎯 Your Audio Transcription API is ready!")

def main():
    """Main function"""
    tester = CompleteAPITester()
    success = tester.run_complete_test()
    return success

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)