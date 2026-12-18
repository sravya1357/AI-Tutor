"""Fast offline translator contracts. No model or network access required."""
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import audio_translation as translation


def test_protected_formulas_variables_acronyms_and_numbers_round_trip():
    source='Find on n elements uses O(alpha(n)); n-1 operations use HRTFs and 15 nodes at 0.5 Hz.'
    masked,mapping=translation.protect(source,['Find'])
    assert 'O(alpha(n))' in mapping.values() and 'HRTFs' in mapping.values()
    assert 'n' in mapping.values() and 'n-1' in mapping.values() and '0.5' in mapping.values()
    assert translation.restore(masked,mapping)==source
    with pytest.raises(translation.TranslationError,match='protected'):
        translation.restore(masked+next(iter(mapping)),mapping)
    with pytest.raises(translation.TranslationError,match='protected'):
        translation.restore('नया पाठ',mapping)


def test_splitting_preserves_content_and_keeps_formula_intact():
    formula='O(alpha(n))'
    source='First explain the assumptions, then use '+formula+' to describe amortized complexity in the example.'
    left,right=translation.split_source(source,[])
    assert left+' '+right==source
    assert formula in left or formula in right
    with pytest.raises(translation.TranslationError):
        translation.split_source('O(alpha(n))',[])


def test_worked_arithmetic_and_grouped_numbers_are_protected_together():
    source='An MLA in a population of 10,000 has value = 10,000 / 2 * 1/100 = 50.'
    masked,mapping=translation.protect(source,['MLA'])
    assert '10,000 / 2 * 1/100 = 50' in mapping.values()
    assert '10,000' in mapping.values()
    assert translation.restore(masked,mapping)==source
    ordinal='The 10th Finance Commission recommended 29%.'
    masked,mapping=translation.protect(ordinal,[])
    assert '10th' in mapping.values() and '29%' in mapping.values()
    assert translation.restore(masked,mapping)==ordinal


def test_missing_anchor_retries_smaller_original_fragments(monkeypatch):
    class Processor:
        def __init__(self, **kwargs): pass
        def preprocess_batch(self, texts, **kwargs): return texts
        def postprocess_batch(self, texts, **kwargs): return texts
    class Tokenizer:
        calls=0
        def __call__(self, texts, **kwargs):
            self.text=texts[0]
            return {'input_ids':np.array([[1,2]])}
        def batch_decode(self, *args, **kwargs):
            self.calls+=1
            return ['Missing anchors.' if self.calls==1 else self.text]
    engine=translation.IndicTranslator()
    monkeypatch.setattr(engine,'load',lambda:None)
    engine.config={'timeout_seconds':30,'beams':1}
    engine.tokenizer=Tokenizer();engine.processor_type=Processor
    engine.torch=SimpleNamespace(inference_mode=nullcontext)
    engine.model=SimpleNamespace(config=SimpleNamespace(max_source_positions=256,max_target_positions=256,eos_token_id=2),
                                 generate=lambda **kwargs:np.array([[2,3,2]]))
    source='DSU follows the input and CPU follows the output.'
    assert engine.translate(source,'hi')==source
    assert engine.tokenizer.calls==3


@pytest.mark.parametrize('text,terms,result',[
    ('O(alpha(n))',[],True),('2 + 2 = 4',[],True),('CPU',[],True),
    ('Find follows the root.',['Find','root'],False),('A sentence.',[],False)])
def test_only_genuine_literal_notation_can_bypass_translation(text,terms,result):
    assert translation.literal_only(text,terms)==result


def test_literal_formula_does_not_load_a_model():
    engine=translation.IndicTranslator()
    assert engine.translate('O(alpha(n))','hi')=='O(alpha(n))'
    assert engine.model is None


def test_missing_model_fails_before_loading_dependencies(tmp_path,monkeypatch):
    monkeypatch.setenv('AUDIO_TRANSLATOR_MODEL_DIR',str(tmp_path))
    with pytest.raises(translation.TranslationError,match='not installed'):
        translation.IndicTranslator().translate('A real sentence.','hi')


def test_wrong_revision_is_rejected(tmp_path,monkeypatch):
    monkeypatch.setenv('AUDIO_TRANSLATOR_MODEL_DIR',str(tmp_path))
    (tmp_path/'pilot-manifest.json').write_text(json.dumps(dict(repository=translation.REPOSITORY,revision='wrong')))
    with pytest.raises(translation.TranslationError,match='revision'):
        translation.IndicTranslator().load()


def test_incomplete_manifest_is_rejected_before_importing_model(tmp_path,monkeypatch):
    monkeypatch.setenv('AUDIO_TRANSLATOR_MODEL_DIR',str(tmp_path))
    (tmp_path/'pilot-manifest.json').write_text(json.dumps(dict(
        repository=translation.REPOSITORY,revision=translation.REVISION,sha256={})))
    with pytest.raises(translation.TranslationError,match='incomplete'):
        translation.IndicTranslator().load()


def test_configuration_is_cpu_bounded(monkeypatch):
    monkeypatch.setenv('AUDIO_TRANSLATOR_BEAMS','100')
    with pytest.raises(translation.TranslationError):translation.configuration()


def test_translator_revision_matches_setup_utility():
    from scripts import setup_audio_translator
    assert translation.REPOSITORY==setup_audio_translator.REPOSITORY
    assert translation.REVISION==setup_audio_translator.REVISION
