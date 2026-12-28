require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  s.name         = "react-native-litert-lm"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.homepage     = package["homepage"]
  s.license      = package["license"]
  s.authors      = package["author"]
  s.platforms    = { :ios => "15.1" }
  s.module_name  = "LiteRTLM"
  s.source       = { :git => package["repository"]["url"], :tag => "#{s.version}" }
  
  s.swift_version = '5.9'

  s.source_files = [
    # Swift, Objective-C/C++ implementation & autolinking
    "ios/*.{swift,m,mm}",
    # Nitrogen generated iOS bridge & shared C++ interfaces
    "nitrogen/generated/ios/**/*.{mm,swift}",
    "nitrogen/generated/shared/c++/**/*.{hpp,cpp}",
  ]

  # Prebuilt LiteRT-LM C engine (xcframework, 100 MB). It isn't in the npm
  # tarball, and an npm install script is no place to fetch it: npm 12 and pnpm
  # run none that the app hasn't approved. The script does nothing while the
  # framework of the pinned engine is there, so it can run on every evaluation.
  download_script = File.join(__dir__, 'scripts/download-ios-frameworks.sh')
  unless system('bash', download_script)
    # Expo doesn't show what the script printed
    raise "could not download the LiteRT-LM iOS framework. To see why, run: bash '#{download_script}'"
  end
  s.vendored_frameworks = 'ios/Pods/CLiteRTLM.xcframework'

  s.pod_target_xcconfig = {
    'CLANG_CXX_LANGUAGE_STANDARD' => 'c++20',
    'SWIFT_VERSION' => '5.9',
    'HEADER_SEARCH_PATHS' => [
      '"$(PODS_TARGET_SRCROOT)/nitrogen/generated/shared/c++"',
      '"$(PODS_TARGET_SRCROOT)/nitrogen/generated/ios"',
    ].join(' '),
    'OTHER_LDFLAGS' => '$(inherited) -ObjC',
    # CLiteRTLM.xcframework has no x86_64 simulator slice (ARM-only policy);
    # without this, generic simulator builds compile both archs and the
    # CLiteRTLM module resolves for neither.
    'EXCLUDED_ARCHS[sdk=iphonesimulator*]' => 'x86_64',
  }

  # Load nitrogen autolinking
  load 'nitrogen/generated/ios/LiteRTLM+autolinking.rb'
  add_nitrogen_files(s)

  # Core React Native dependencies
  s.dependency 'React-jsi'
  s.dependency 'React-callinvoker'
  s.dependency 'ReactCommon/turbomodule/core'

  # Apple frameworks needed by LiteRT-LM engine
  # Metal/MPS: GPU inference, Accelerate: BLAS/LAPACK, CoreML: delegate
  s.frameworks = ['Metal', 'MetalPerformanceShaders', 'Accelerate', 'CoreML', 'CoreGraphics']
  s.libraries = ['c++']

  s.test_spec 'Tests' do |test_spec|
    test_spec.source_files = 'ios/Tests/**/*.{swift}'
  end

  install_modules_dependencies(s)
end

