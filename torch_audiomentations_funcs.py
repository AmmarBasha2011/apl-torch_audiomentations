"""مولّد تلقائياً — مكتبة torch_audiomentations لـ APL.

مكتبة torch_audiomentations للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية torch_audiomentations، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

TORCH_AUDIOMENTATIONS_FUNCS = {
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بادينج_بادينج": "torch_audiomentations.augmentations.padding.Padding",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بادينج_بادينج_ابلي_ترانسفورم": "torch_audiomentations.augmentations.padding.Padding.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بادينج_بادينج_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.padding.Padding.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_باكجراوند_نويس_أضف_باكجراوند_نويس": "torch_audiomentations.augmentations.background_noise.AddBackgroundNoise",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_باكجراوند_نويس_أضف_باكجراوند_نويس_ابلي_ترانسفورم": "torch_audiomentations.augmentations.background_noise.AddBackgroundNoise.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_باكجراوند_نويس_أضف_باكجراوند_نويس_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.background_noise.AddBackgroundNoise.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_باكجراوند_نويس_أضف_باكجراوند_نويس_عشوائي_باكجراوند": "torch_audiomentations.augmentations.background_noise.AddBackgroundNoise.random_background",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_باند_إيقاف_صفّي_باند_إيقاف_صفّي": "torch_audiomentations.augmentations.band_stop_filter.BandStopFilter",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_باند_إيقاف_صفّي_باند_إيقاف_صفّي_ابلي_ترانسفورم": "torch_audiomentations.augmentations.band_stop_filter.BandStopFilter.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_باند_باس_صفّي_باند_باس_صفّي": "torch_audiomentations.augmentations.band_pass_filter.BandPassFilter",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_باند_باس_صفّي_باند_باس_صفّي_ابلي_ترانسفورم": "torch_audiomentations.augmentations.band_pass_filter.BandPassFilter.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_باند_باس_صفّي_باند_باس_صفّي_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.band_pass_filter.BandPassFilter.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بولاريتي_ينفيرسيون_بولاريتي_ينفيرسيون": "torch_audiomentations.augmentations.polarity_inversion.PolarityInversion",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بولاريتي_ينفيرسيون_بولاريتي_ينفيرسيون_ابلي_ترانسفورم": "torch_audiomentations.augmentations.polarity_inversion.PolarityInversion.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بيتش_شيفت_بيتش_شيفت": "torch_audiomentations.augmentations.pitch_shift.PitchShift",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بيتش_شيفت_بيتش_شيفت_ابلي_ترانسفورم": "torch_audiomentations.augmentations.pitch_shift.PitchShift.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بيتش_شيفت_بيتش_شيفت_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.pitch_shift.PitchShift.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بيك_نورماليزاتيون_بيك_نورماليزاتيون": "torch_audiomentations.augmentations.peak_normalization.PeakNormalization",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بيك_نورماليزاتيون_بيك_نورماليزاتيون_ابلي_ترانسفورم": "torch_audiomentations.augmentations.peak_normalization.PeakNormalization.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_بيك_نورماليزاتيون_بيك_نورماليزاتيون_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.peak_normalization.PeakNormalization.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_جين_جين": "torch_audiomentations.augmentations.gain.Gain",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_جين_جين_ابلي_ترانسفورم": "torch_audiomentations.augmentations.gain.Gain.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_جين_جين_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.gain.Gain.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_سبليك_اوت_سبليك_اوت": "torch_audiomentations.augmentations.splice_out.SpliceOut",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_سبليك_اوت_سبليك_اوت_ابلي_ترانسفورم": "torch_audiomentations.augmentations.splice_out.SpliceOut.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_سبليك_اوت_سبليك_اوت_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.splice_out.SpliceOut.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_شوفل_تشانيلس_شوفل_تشانيلس": "torch_audiomentations.augmentations.shuffle_channels.ShuffleChannels",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_شوفل_تشانيلس_شوفل_تشانيلس_ابلي_ترانسفورم": "torch_audiomentations.augmentations.shuffle_channels.ShuffleChannels.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_شوفل_تشانيلس_شوفل_تشانيلس_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.shuffle_channels.ShuffleChannels.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_شيفت_شيفت": "torch_audiomentations.augmentations.shift.Shift",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_شيفت_شيفت_ابلي_ترانسفورم": "torch_audiomentations.augmentations.shift.Shift.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_شيفت_شيفت_جبو": "torch_audiomentations.augmentations.shift.shift_gpu",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_شيفت_شيفت_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.shift.Shift.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_شيفت_شيفت_كبو": "torch_audiomentations.augmentations.shift.shift_cpu",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_شيفت_شيفت_هل_عينة_معدل_ريكويريد": "torch_audiomentations.augmentations.shift.Shift.is_sample_rate_required",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_عشوائي_كروب_عشوائي_كروب": "torch_audiomentations.augmentations.random_crop.RandomCrop",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_عشوائي_كروب_عشوائي_كروب_فوروارد": "torch_audiomentations.augmentations.random_crop.RandomCrop.forward",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_كولوريد_نويس_أضف_كولوريد_نويس": "torch_audiomentations.augmentations.colored_noise.AddColoredNoise",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_كولوريد_نويس_أضف_كولوريد_نويس_ابلي_ترانسفورم": "torch_audiomentations.augmentations.colored_noise.AddColoredNoise.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_كولوريد_نويس_أضف_كولوريد_نويس_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.colored_noise.AddColoredNoise.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_لو_باس_صفّي_لو_باس_صفّي": "torch_audiomentations.augmentations.low_pass_filter.LowPassFilter",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_لو_باس_صفّي_لو_باس_صفّي_ابلي_ترانسفورم": "torch_audiomentations.augmentations.low_pass_filter.LowPassFilter.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_لو_باس_صفّي_لو_باس_صفّي_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.low_pass_filter.LowPassFilter.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_ميكس_ميكس": "torch_audiomentations.augmentations.mix.Mix",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_ميكس_ميكس_ابلي_ترانسفورم": "torch_audiomentations.augmentations.mix.Mix.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_ميكس_ميكس_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.mix.Mix.randomize_parameters",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_هيغ_باس_صفّي_هيغ_باس_صفّي": "torch_audiomentations.augmentations.high_pass_filter.HighPassFilter",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_هيغ_باس_صفّي_هيغ_باس_صفّي_ابلي_ترانسفورم": "torch_audiomentations.augmentations.high_pass_filter.HighPassFilter.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_وقت_ينفيرسيون_وقت_ينفيرسيون": "torch_audiomentations.augmentations.time_inversion.TimeInversion",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_وقت_ينفيرسيون_وقت_ينفيرسيون_ابلي_ترانسفورم": "torch_audiomentations.augmentations.time_inversion.TimeInversion.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_يدينتيتي_يدينتيتي": "torch_audiomentations.augmentations.identity.Identity",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_يدينتيتي_يدينتيتي_ابلي_ترانسفورم": "torch_audiomentations.augmentations.identity.Identity.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_يمبولس_ريسبونس_ابلي_يمبولس_ريسبونس": "torch_audiomentations.augmentations.impulse_response.ApplyImpulseResponse",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_يمبولس_ريسبونس_ابلي_يمبولس_ريسبونس_ابلي_ترانسفورم": "torch_audiomentations.augmentations.impulse_response.ApplyImpulseResponse.apply_transform",
    "تورتش_اوديومينتاتيونس_اوجمينتاتيونس_يمبولس_ريسبونس_ابلي_يمبولس_ريسبونس_راندوميز_باراميتيرس": "torch_audiomentations.augmentations.impulse_response.ApplyImpulseResponse.randomize_parameters",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_أساس_وافيفورم_ترانسفورم": "torch_audiomentations.core.transforms_interface.BaseWaveformTransform",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_أساس_وافيفورم_ترانسفورم_ابلي_ترانسفورم": "torch_audiomentations.core.transforms_interface.BaseWaveformTransform.apply_transform",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_أساس_وافيفورم_ترانسفورم_راندوميز_باراميتيرس": "torch_audiomentations.core.transforms_interface.BaseWaveformTransform.randomize_parameters",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_أساس_وافيفورم_ترانسفورم_سيرياليز_باراميتيرس": "torch_audiomentations.core.transforms_interface.BaseWaveformTransform.serialize_parameters",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_أساس_وافيفورم_ترانسفورم_فريز_باراميتيرس": "torch_audiomentations.core.transforms_interface.BaseWaveformTransform.freeze_parameters",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_أساس_وافيفورم_ترانسفورم_فوروارد": "torch_audiomentations.core.transforms_interface.BaseWaveformTransform.forward",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_أساس_وافيفورم_ترانسفورم_هل_تارجيت_ريكويريد": "torch_audiomentations.core.transforms_interface.BaseWaveformTransform.is_target_required",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_أساس_وافيفورم_ترانسفورم_هل_عينة_معدل_ريكويريد": "torch_audiomentations.core.transforms_interface.BaseWaveformTransform.is_sample_rate_required",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_أساس_وافيفورم_ترانسفورم_ونفريز_باراميتيرس": "torch_audiomentations.core.transforms_interface.BaseWaveformTransform.unfreeze_parameters",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_مولتيتشانيل_اوديو_نوت_سوبورتيد_استثناء": "torch_audiomentations.core.transforms_interface.MultichannelAudioNotSupportedException",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_نمط_نوت_سوبورتيد_استثناء": "torch_audiomentations.core.transforms_interface.ModeNotSupportedException",
    "تورتش_اوديومينتاتيونس_كور_ترانسفورمس_ينتيرفاك_يمبتي_مسار_استثناء": "torch_audiomentations.core.transforms_interface.EmptyPathException",
    "تورتش_اوديومينتاتيونس_كور_كومبوسيتيون_أساس_كومبوس": "torch_audiomentations.core.composition.BaseCompose",
    "تورتش_اوديومينتاتيونس_كور_كومبوسيتيون_أساس_كومبوس_فريز_باراميتيرس": "torch_audiomentations.core.composition.BaseCompose.freeze_parameters",
    "تورتش_اوديومينتاتيونس_كور_كومبوسيتيون_أساس_كومبوس_ونفريز_باراميتيرس": "torch_audiomentations.core.composition.BaseCompose.unfreeze_parameters",
    "تورتش_اوديومينتاتيونس_كور_كومبوسيتيون_سوم_من": "torch_audiomentations.core.composition.SomeOf",
    "تورتش_اوديومينتاتيونس_كور_كومبوسيتيون_سوم_من_راندوميز_باراميتيرس": "torch_audiomentations.core.composition.SomeOf.randomize_parameters",
    "تورتش_اوديومينتاتيونس_كور_كومبوسيتيون_سوم_من_فوروارد": "torch_audiomentations.core.composition.SomeOf.forward",
    "تورتش_اوديومينتاتيونس_كور_كومبوسيتيون_كومبوس": "torch_audiomentations.core.composition.Compose",
    "تورتش_اوديومينتاتيونس_كور_كومبوسيتيون_كومبوس_فوروارد": "torch_audiomentations.core.composition.Compose.forward",
    "تورتش_اوديومينتاتيونس_كور_كومبوسيتيون_واحد_من": "torch_audiomentations.core.composition.OneOf",
    "تورتش_اوديومينتاتيونس_وتيلس_إعداد_جلب_كلاس_حسب_اسم": "torch_audiomentations.utils.config.get_class_by_name",
    "تورتش_اوديومينتاتيونس_وتيلس_إعداد_فروم_قاموس": "torch_audiomentations.utils.config.from_dict",
    "تورتش_اوديومينتاتيونس_وتيلس_إعداد_فروم_يامل": "torch_audiomentations.utils.config.from_yaml",
    "تورتش_اوديومينتاتيونس_وتيلس_دسب_كالكولات_ديسيريد_نويس_رمس": "torch_audiomentations.utils.dsp.calculate_desired_noise_rms",
    "تورتش_اوديومينتاتيونس_وتيلس_دسب_كالكولات_رمس": "torch_audiomentations.utils.dsp.calculate_rms",
    "تورتش_اوديومينتاتيونس_وتيلس_دسب_كونفيرت_امبليتود_راتيو_إلى_ديسيبيلس": "torch_audiomentations.utils.dsp.convert_amplitude_ratio_to_decibels",
    "تورتش_اوديومينتاتيونس_وتيلس_دسب_كونفيرت_ديسيبيلس_إلى_امبليتود_راتيو": "torch_audiomentations.utils.dsp.convert_decibels_to_amplitude_ratio",
    "تورتش_اوديومينتاتيونس_وتيلس_كونفولوتيون_التالي_فاست_طول": "torch_audiomentations.utils.convolution.next_fast_len",
    "تورتش_اوديومينتاتيونس_وتيلس_كونفولوتيون_التفاف": "torch_audiomentations.utils.convolution.convolve",
    "تورتش_اوديومينتاتيونس_وتيلس_ملف_جد_اوديو_فيليس": "torch_audiomentations.utils.file.find_audio_files",
    "تورتش_اوديومينتاتيونس_وتيلس_ملف_جد_اوديو_فيليس_ين_باثس": "torch_audiomentations.utils.file.find_audio_files_in_paths",
    "تورتش_اوديومينتاتيونس_وتيلس_مولتيتشانيل_هل_مولتيتشانيل": "torch_audiomentations.utils.multichannel.is_multichannel",
    "تورتش_اوديومينتاتيونس_وتيلس_ميل_سكال_كونفيرت_فريكوينسيس_إلى_ميلس": "torch_audiomentations.utils.mel_scale.convert_frequencies_to_mels",
    "تورتش_اوديومينتاتيونس_وتيلس_ميل_سكال_كونفيرت_ميلس_إلى_فريكوينسيس": "torch_audiomentations.utils.mel_scale.convert_mels_to_frequencies",
    "تورتش_اوديومينتاتيونس_وتيلس_وبجيكت_قاموس_وبجيكت_قاموس": "torch_audiomentations.utils.object_dict.ObjectDict",
    "تورتش_اوديومينتاتيونس_وتيلس_يو_اوديو": "torch_audiomentations.utils.io.Audio",
    "تورتش_اوديومينتاتيونس_وتيلس_يو_اوديو_جلب_اوديو_ميتاداتا": "torch_audiomentations.utils.io.Audio.get_audio_metadata",
    "تورتش_اوديومينتاتيونس_وتيلس_يو_اوديو_جلب_نوم_سامبليس": "torch_audiomentations.utils.io.Audio.get_num_samples",
    "تورتش_اوديومينتاتيونس_وتيلس_يو_اوديو_دونميكس_اند_ريسامبل": "torch_audiomentations.utils.io.Audio.downmix_and_resample",
    "تورتش_اوديومينتاتيونس_وتيلس_يو_اوديو_رمس_نورماليز": "torch_audiomentations.utils.io.Audio.rms_normalize",
    "تورتش_اوديومينتاتيونس_وتيلس_يو_اوديو_هل_فاليد": "torch_audiomentations.utils.io.Audio.is_valid",
}

TORCH_AUDIOMENTATIONS_CONSTS = {
}

IMPORT_MODULES = ['torch_audiomentations', 'torch_audiomentations.augmentations.background_noise', 'torch_audiomentations.augmentations.band_pass_filter', 'torch_audiomentations.augmentations.band_stop_filter', 'torch_audiomentations.augmentations.colored_noise', 'torch_audiomentations.augmentations.gain', 'torch_audiomentations.augmentations.high_pass_filter', 'torch_audiomentations.augmentations.identity', 'torch_audiomentations.augmentations.impulse_response', 'torch_audiomentations.augmentations.low_pass_filter', 'torch_audiomentations.augmentations.mix', 'torch_audiomentations.augmentations.padding', 'torch_audiomentations.augmentations.peak_normalization', 'torch_audiomentations.augmentations.pitch_shift', 'torch_audiomentations.augmentations.polarity_inversion', 'torch_audiomentations.augmentations.random_crop', 'torch_audiomentations.augmentations.shift', 'torch_audiomentations.augmentations.shuffle_channels', 'torch_audiomentations.augmentations.splice_out', 'torch_audiomentations.augmentations.time_inversion', 'torch_audiomentations.core.composition', 'torch_audiomentations.core.transforms_interface', 'torch_audiomentations.utils.config', 'torch_audiomentations.utils.convolution', 'torch_audiomentations.utils.dsp', 'torch_audiomentations.utils.file', 'torch_audiomentations.utils.io', 'torch_audiomentations.utils.mel_scale', 'torch_audiomentations.utils.multichannel', 'torch_audiomentations.utils.object_dict']
IMPORT_CHECK = r"(?<![\w.])(?:torch_audiomentations)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

TORCH_AUDIOMENTATIONS_HELP = [
    "# torch_audiomentations - مكتبة torch_audiomentations للغة APL",
]

_TORCH_AUDIOMENTATIONS_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _torch_audiomentations_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in TORCH_AUDIOMENTATIONS_CONSTS:
        return TORCH_AUDIOMENTATIONS_CONSTS[word]
    if word in TORCH_AUDIOMENTATIONS_FUNCS:
        return TORCH_AUDIOMENTATIONS_FUNCS[word] + (open_paren or "")
    return match.group(0)


def TORCH_AUDIOMENTATIONS_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _TORCH_AUDIOMENTATIONS_TOKEN.sub(_torch_audiomentations_replace, text)
