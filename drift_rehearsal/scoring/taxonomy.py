from __future__ import annotations

import re
from typing import Any

def _rx(*alts: str) -> re.Pattern:
    return re.compile('|'.join(alts), re.IGNORECASE)
RX_ZOOM_IN = _rx('\\bzoom(?:ing)?\\s+in\\b', '\\bzoom\\s+closer\\b', '\\bzoom\\b(?!\\s*out)')
RX_ZOOM_OUT = _rx('\\bzoom(?:ing)?\\s+out\\b', '\\bpull\\s+back\\b', '\\bwiden\\s+the\\s+(?:shot|view)\\b')
RX_OUTPAINT = _rx('\\boutpaint', '\\bextend\\s+the\\s+canvas\\b', '\\bextend\\s+the\\s+(?:image|scene|frame|view)\\b', '\\bexpand\\s+the\\s+canvas\\b', '\\breveal\\s+more\\s+of\\b', '\\bshow\\s+more\\s+of\\b')
RX_CROP = _rx('\\bcrop\\b', '\\btrim\\s+the\\s+(?:image|edges)\\b')
RX_REFRAME = _rx('\\bre-?frame\\b', '\\bchange\\s+the\\s+(?:viewpoint|perspective|camera\\s+angle)\\b')
RX_TEXT = _rx('\\btext\\b', '\\bwords?\\b', '\\bletters?\\b', '\\bsign(?:s|age|board)?\\b', '\\blogo\\b', '\\blabel\\b', '\\bcaption\\b', '\\btitle\\s+text\\b', '\\bwriting\\b', '\\bnumbers?\\b', '\\bslogan\\b', '\\bbanner\\b', '\\btypography\\b', '\\bhandwriting\\b')
RX_HUMAN = _rx('\\b(?:person|people|man|men|woman|women|boy|girl|child|children|baby|guy|lady)\\b', '\\bface\\b', '\\bfacial\\b', '\\bhair\\b', '\\bsmil(?:e|ing)\\b', '\\bexpression\\b', '\\bhis\\b', '\\bher\\b', '\\btheir\\b', '\\bskin\\b', '\\beyes?\\b', '\\bhands?\\b', '\\bportrait\\b')
RX_HUMAN_CLOTHING = _rx('\\boutfit\\b', '\\bclothing\\b', '\\bclothes\\b', '\\bdress\\b', '\\bshirt\\b', '\\bjacket\\b', '\\bblazer\\b', '\\bsuit\\b', '\\bhat\\b', '\\bcostume\\b', '\\battire\\b', '\\buniform\\b')
RX_HUMAN_EXPR = _rx('\\bsmil(?:e|ing)\\b', '\\bexpression\\b', '\\bfrown\\b', '\\blaugh(?:ing)?\\b', '\\bpose\\b', '\\bgaze\\b')
RX_STYLE = _rx('\\bstyle\\b', '\\bstyliz', '\\banime\\b', '\\bmanga\\b', '\\bcartoon\\b', '\\bcomic\\b', '\\bwatercolou?r\\b', '\\boil\\s+painting\\b', '\\bsketch\\b', '\\bvan\\s+gogh\\b', '\\bghibli\\b', '\\bpixar\\b', '\\bpop\\s+art\\b', '\\bimpressionis', '\\bcel-?shad', '\\bgraphic\\s+novel\\b', '\\bsimpsoniz', '\\bsticker-?if', '\\bpainting\\b', '\\billustration\\b', '\\brender(?:ed|ing)?\\s+(?:as|in|like)\\b', '\\bclayma', '\\bvoxel\\b', '\\bpixel\\s+art\\b', '\\blow\\s+poly\\b', '\\b3d\\s+render\\b')
RX_FILTER = _rx('\\bfilter\\b', '\\bvhs\\b', '\\bfilm\\s+grain\\b', '\\bvignette\\b', '\\bsepia\\b', '\\bblack\\s+and\\s+white\\b', '\\bmonochrome\\b', '\\bgrayscale\\b', '\\bvintage\\b', '\\bretro\\b', '\\bfaded\\b', '\\bpolaroid\\b', '\\blomo\\b', '\\bhdr\\b')
RX_TONE = _rx('\\bcolor\\s+tone\\b', '\\bcolour\\s+tone\\b', '\\btonal\\b', '\\bpalette\\b', '\\bwarmer?\\b', '\\bcooler?\\b', '\\bsaturation\\b', '\\bdesaturat', '\\bwhite\\s+balance\\b', '\\bhue\\b', '\\btint\\b', '\\bcontrast\\b', '\\bbrightness\\b', '\\bexposure\\b', '\\bvibran')
RX_LIGHTING = _rx('\\blighting\\b', '\\bgolden\\s+hour\\b', '\\bbacklit\\b', '\\bshadows?\\b', '\\billuminat', '\\bsunlight\\b', '\\bglow\\b', '\\bdramatic\\s+light')
RX_WEATHER = _rx('\\bweather\\b', '\\brain(?:y|ing)?\\b', '\\bsnow(?:y|ing|fall)?\\b', '\\bfog(?:gy)?\\b', '\\bmist(?:y)?\\b', '\\bstorm(?:y)?\\b', '\\bsunny\\b', '\\bovercast\\b', '\\bcloudy\\b', '\\bwinter\\b', '\\bsummer\\b', '\\bautumn\\b', '\\bfall\\s+season\\b', '\\bspring\\b', '\\bnight(?:time)?\\b', '\\bdaytime\\b', '\\bsunset\\b', '\\bsunrise\\b', '\\bdusk\\b', '\\bdawn\\b', '\\bseason\\b')
RX_BACKGROUND = _rx('\\bbackground\\b', '\\bbackdrop\\b', '\\benvironment\\b', '\\bsurroundings\\b', '\\bsetting\\b', '\\bscenery\\b')
RX_ADD = _rx('^\\s*add\\b', '\\badd\\s+(?:a|an|the|some|more)\\b', '\\bplace\\s+(?:a|an|the)\\b', '\\binsert\\b', '\\bput\\s+(?:a|an|the)\\b', '\\bgive\\s+\\w+\\s+(?:a|an)\\b')
RX_REMOVE = _rx('^\\s*(?:remove|delete|erase)\\b', '\\btake\\s+out\\b', '\\bget\\s+rid\\s+of\\b', '\\bclear\\s+(?:away|out)\\b')
RX_REPLACE = _rx('^\\s*(?:replace|swap|substitute)\\b', '\\breplace\\s+.*\\bwith\\b', '\\bswap\\s+.*\\bfor\\b', '\\bturn\\s+.*\\binto\\s+(?:a|an|the)\\b')
RX_RELOCATE = _rx('^\\s*(?:relocate|reposition)\\b', '\\b(?:relocate|reposition)\\s+the\\b', "\\b(?:move|shift|slide|nudge)\\s+(?:the\\s+)?[\\w'\\-\\s]{1,50}?\\b(?:to|toward|towards|into|onto)\\s+the\\s+(?:left|right|top|bottom|upper|lower|centre|center|middle|front|back|rear|foreground|background|corner|side|edge|other\\s+side)\\b")
RX_RECOLOR = _rx('\\bchange\\s+the\\s+colou?r\\b', '\\brecolou?r\\b', '\\bcolou?r\\s+of\\s+.*\\bto\\b', '\\bfrom\\s+\\w+\\s+to\\s+\\w+\\b', '\\bmake\\s+.*\\b(?:red|blue|green|yellow|black|white|purple|orange|pink|brown|gray|grey|golden|silver)\\b')
RX_MATERIAL = _rx('\\bmaterial\\b', '\\btexture\\b', '\\bmade\\s+of\\b', '\\b(?:marble|wooden|metal|glass|plastic|leather|fabric|stone|ceramic|chrome)\\b')
RX_SHAPE = _rx('\\bshape\\b', '\\bmake\\s+.*\\b(?:taller|shorter|wider|narrower|bigger|smaller|larger|longer)\\b', '\\b\\d+%\\s+(?:larger|smaller|bigger)\\b', '\\bresize\\b', '\\benlarge\\b')
RX_REVERT = _rx('\\brevert\\b', '\\brestore\\b', '\\bundo\\b', '\\bback\\s+to\\s+(?:its|the)\\s+original\\b', '\\bback\\s+to\\s+normal\\b')
RX_VAGUE = _rx('\\bmore\\s+(?:aesthetic|beautiful|appealing|interesting|pleasing|attractive|artistic)\\b', '\\bmake\\s+it\\s+(?:better|nicer|prettier|cooler|look\\s+good)\\b', '\\bimprove\\s+(?:the\\s+)?(?:overall\\s+)?(?:composition|quality|look|aesthetics?)\\b', '\\benhance\\s+(?:it|the\\s+image)\\s*$', '\\bgeneral(?:ly)?\\s+improve\\b')
RX_GLOBAL_SCOPE = _rx('\\bentire\\s+(?:image|scene|photo|picture)\\b', '\\bwhole\\s+(?:image|scene)\\b', '\\boverall\\b', '\\bglobal(?:ly)?\\b', "\\bthe\\s+image's\\b", '\\bacross\\s+the\\s+(?:image|scene)\\b', '\\beverything\\b')

def _classify_operation(p: str) -> str:
    """Classify an editing instruction."""
    if RX_OUTPAINT.search(p):
        return 'outpaint'
    if RX_ZOOM_OUT.search(p):
        return 'zoom_out'
    if RX_ZOOM_IN.search(p):
        return 'zoom_in'
    if RX_CROP.search(p):
        return 'crop'
    if RX_REFRAME.search(p):
        return 'reframe'
    if RX_REVERT.search(p):
        return 'revert'
    if RX_VAGUE.search(p):
        return 'quality_enhance'
    if RX_REMOVE.search(p):
        return 'remove_object'
    if RX_REPLACE.search(p):
        return 'replace_object'
    if RX_RELOCATE.search(p):
        return 'relocate_object'
    if RX_TEXT.search(p):
        return 'text_edit'
    if RX_MATERIAL.search(p):
        return 'change_material'
    if RX_SHAPE.search(p):
        return 'change_shape'
    if RX_HUMAN_CLOTHING.search(p):
        return 'human_clothing'
    if RX_HUMAN_EXPR.search(p):
        return 'human_expression'
    if RX_RECOLOR.search(p) and (not RX_GLOBAL_SCOPE.search(p)):
        return 'recolor'
    if RX_ADD.search(p):
        return 'add_object'
    if RX_STYLE.search(p):
        return 'style_transfer'
    if RX_FILTER.search(p):
        return 'apply_filter'
    if RX_WEATHER.search(p):
        return 'weather_season'
    if RX_LIGHTING.search(p):
        return 'lighting'
    if RX_TONE.search(p):
        return 'color_tone'
    if RX_BACKGROUND.search(p):
        return 'background_replace'
    if RX_HUMAN.search(p):
        return 'human_attribute'
    return 'other'
_OP_TO_CATEGORY = {'zoom_in': 'scale_perspective', 'zoom_out': 'scale_perspective', 'reframe': 'scale_perspective', 'crop': 'scale_perspective', 'outpaint': 'spatial_layout', 'add_object': 'object_level', 'remove_object': 'object_level', 'replace_object': 'object_level', 'relocate_object': 'object_level', 'change_material': 'object_level', 'change_shape': 'object_level', 'resize_object': 'object_level', 'recolor': 'pixel_photometric', 'color_tone': 'pixel_photometric', 'lighting': 'pixel_photometric', 'apply_filter': 'pixel_photometric', 'style_transfer': 'stylistic', 'render_mode': 'stylistic', 'weather_season': 'scene_composition', 'background_replace': 'scene_composition', 'text_edit': 'text_symbol', 'human_attribute': 'human_centric', 'human_expression': 'human_centric', 'human_clothing': 'human_centric', 'revert': 'pixel_photometric', 'quality_enhance': 'pixel_photometric', 'other': 'object_level'}
_OP_TO_BRANCH_SCOPE = {'zoom_in': ('geometry', 'global'), 'zoom_out': ('geometry', 'global'), 'outpaint': ('geometry', 'global'), 'crop': ('geometry', 'global'), 'reframe': ('geometry', 'global'), 'add_object': ('local', 'local'), 'remove_object': ('local', 'local'), 'replace_object': ('local', 'local'), 'relocate_object': ('local', 'local'), 'recolor': ('local', 'local'), 'change_material': ('local', 'local'), 'change_shape': ('local', 'local'), 'resize_object': ('local', 'local'), 'text_edit': ('text', 'local'), 'human_attribute': ('human', 'local'), 'human_expression': ('human', 'local'), 'human_clothing': ('human', 'local'), 'style_transfer': ('global_style', 'global'), 'apply_filter': ('global_style', 'global'), 'render_mode': ('global_style', 'global'), 'color_tone': ('global_style', 'global'), 'lighting': ('global_style', 'global'), 'weather_season': ('global_style', 'global'), 'background_replace': ('local', 'local'), 'revert': ('global_style', 'global'), 'quality_enhance': ('global_style', 'global'), 'other': ('local', 'local')}

def classify_prompt(prompt: str) -> dict[str, Any]:
    """Classify an editing instruction."""
    p = (prompt or '').strip()
    op = _classify_operation(p)
    branch, scope = _OP_TO_BRANCH_SCOPE[op]
    if scope == 'local' and RX_GLOBAL_SCOPE.search(p) and (op in ('recolor', 'change_material', 'other')):
        branch, scope = ('global_style', 'global')
    flags = []
    if RX_TEXT.search(p):
        flags.append('text')
    if RX_HUMAN.search(p) or RX_HUMAN_CLOTHING.search(p):
        flags.append('human')
    return {'edit_operation': op, 'edit_category': _OP_TO_CATEGORY[op], 'rubric_branch': branch, 'edit_scope': scope, 'content_flags': flags, 'label_source': 'rule' if op != 'other' else 'rule_fallback'}
