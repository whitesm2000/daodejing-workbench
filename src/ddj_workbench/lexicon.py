"""Bilingual scholarly concept lexicon: English Daoist vocabulary -> Classical Chinese terms.

The lexicon is deliberately *conceptual*, in the way a Daoist philology glossary is: each entry
ties a family of English words used in translations and secondary literature to the graphs and
phrases a reader would look for in the witnesses and commentaries. There is no question-to-chapter
lookup anywhere: an entry never names a chapter and never mentions an evaluation question. That
keeps the M2 baseline honest, so that Milestone 3 neural retrievers are compared against a genuine
lexical-plus-glossary system rather than against a hand-tuned answer key.

Entry format: ``(key, english phrases separated by '|', Chinese terms separated by ',')``.
Chinese terms of one character are matched as unigrams; longer terms contribute bigrams.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Concept:
    key: str
    english: tuple[str, ...]
    chinese: tuple[str, ...]


@dataclass(frozen=True)
class ExpandedTerm:
    term: str
    weight: float
    concept: str
    matched: str


_RAW: tuple[tuple[str, str, str], ...] = (
    ("dao", "dao|tao|the way of", "道"),
    ("name", "name|names|naming|nameless|namelessness|unnamed|unnamable|name that can be named", "名,無名,可名"),
    ("non-action", "non-action|nonaction|wu wei|wuwei|effortless action|non-doing|not acting|non-interference|"
                   "doing nothing|without acting|without striving|non-assertion|action without action", "無為,亡為,為無為,無不為"),
    ("uncarved-block", "uncarved block|uncarved wood|uncarved|unhewn|unworked|plainness|simplicity|raw silk", "樸,朴,見素抱樸,素"),
    ("straw-dogs", "straw dog|straw dogs|sacrificial dogs|ritual dogs", "芻狗,不仁"),
    ("bellows", "bellows|bellow|forge bellows|breath-pipe", "橐籥,天地之間,動而愈出"),
    ("valley-spirit", "valley spirit|spirit of the valley|spirit of the valley never dies|valley god", "谷神,不死,玄牝"),
    ("taboo", "naming taboo|taboo|taboos|name avoidance|avoided character|avoided graph|emperor wen|liu bang|"
              "liu heng|han emperor|taboo avoidance", "恆,常,邦,國"),
    ("small-state", "small state|small country|small states|few people|fewer people|small population|tiny state", "小國寡民,小國,寡民"),
    ("cooking-fish", "cooking a small fish|cook a small fish|small fish|fry a small fish|cooking fish|fish cooking", "烹小鮮,治大國,小鮮"),
    ("water", "water|watery|waters|flowing water|like water|supreme good", "水,上善若水,善利萬物"),
    ("soft-weak", "soft|softness|weak|weakness|yielding|tender|supple|flexible|pliant|gentle|gentleness", "柔,弱,柔弱"),
    ("hard-strong", "hard|stiff|rigid|stiffness|brittle|inflexible|unyielding|strong", "堅強,剛,強"),
    ("sage", "sage|sages|sagely|wise ruler|sage ruler|sage-king|sage king|holy man|saint|sainthood|sagehood", "聖人,聖"),
    ("warfare", "war|wars|warfare|weapon|weapons|military|army|armies|battle|battles|soldier|soldiers|arms|"
                "warrior|warriors|fighting|conquest|commander", "兵,佳兵,戰,師"),
    ("return", "return|returning|reversal|reverse|reversion|going back|cyclical|cycle|turning back|revert|recur", "反,復,歸,歸根,反者道之動"),
    ("mystery", "mystery|mysterious|mysteries|dark|darkness|profound|obscure|obscurity|mysterious virtue|"
                "mysterious female|deep mystery", "玄,玄德,玄之又玄"),
    ("subtle", "subtle|subtlety|subtleties|marvel|marvelous|wondrous|wonder|minute|the subtle", "微,妙,眾妙"),
    ("mother", "mother|maternal|matrix|mother of the world|mother of all", "母,天下母"),
    ("origin", "origin|origins|source|beginning of all|first beginning|ancestor of all things|progenitor", "始,宗,天地之始"),
    ("female-valley", "female|feminine|mare|valley|lowland|low place|ravine|gorge|hollow of the valley", "牝,谷,雌"),
    ("benevolence", "benevolence|benevolent|humaneness|humane|humanity|ren|kindness|goodwill|compassionate love", "仁,仁慈"),
    ("righteousness", "righteousness|righteous|rightness|yi|duty|moral duty|justice|moral obligation", "義"),
    ("ritual", "ritual|rites|ritual propriety|propriety|ceremony|ceremonial|etiquette|li", "禮,忠信之薄"),
    ("sageliness-wisdom", "sageliness|abandon sageliness|eliminate sageliness|renounce sageliness|cleverness|clever|"
                          "wisdom|wise|discrimination|disputation|sophistry|eloquence|rhetoric|argumentation|debate", "聖,智,辯,絕聖棄智"),
    ("desire", "desire|desires|desiring|wanting|craving|passion|passions|appetite|appetites|covetousness|ambition", "欲,無欲,寡欲,多欲"),
    ("stillness", "stillness|still|tranquility|tranquillity|quiet|quietude|quietness|calm|calmness|serenity|serene|"
                  "peace|peaceful|repose|rest", "靜,清靜,歸根曰靜"),
    ("emptiness", "emptiness|empty|void|hollow|vacuity|vacant|empty vessel|emptying|empty the heart", "虛,沖,空,虛其心"),
    ("contentment", "contentment|content|contented|enough|knowing when to stop|knowing sufficiency|moderation|"
                    "sufficiency|restraint|satisfied|satisfaction|self-restraint|knowing contentment", "知足,知止,足,止"),
    ("cosmogony", "cosmogony|cosmogonic|cosmology|cosmological|creation|generation of things|dao gave birth to one|"
                  "one gives birth to two|one begets two|dao produced one|birth of the myriad|emerge from the dao", "道生一,一生二,二生三,三生萬物"),
    ("three-treasures", "three treasures|three jewels|compassion|frugality|thrift|thrifty|parsimony|"
                        "not daring to be first|not presuming to be first", "三寶,慈,儉,不敢為天下先"),
    ("craft-profit", "craft|crafts|skill|skills|ingenuity|artifice|cunning|profit|profits|gain|advantage|clever tricks|"
                     "technology|utility of tools|sharp tools", "巧,利,絕巧棄利"),
    ("filial", "filial|filial piety|parental love|parental affection|family|kinship|six relations|family harmony|"
               "relatives|children and parents", "孝,慈,孝慈,六親"),
    ("virtue", "virtue|virtues|power|potency|inner power|moral power|te|de|efficacy|integrity|virtuous|virtue and power", "德,上德,下德"),
    ("harmony", "harmony|harmonious|harmonize|harmonise|balance|balanced|blend|blending|concord|equilibrium", "和,沖氣以為和,中和"),
    ("humility", "humility|humble|humbleness|lowliness|modesty|modest|self-effacement|taking the lower position|"
                 "rivers and seas|lowly position|low position|humbling", "下,百谷王,謙下,不爭"),
    ("government", "tax|taxes|taxation|government|governance|politics|political|administration|governing|"
                   "rulership|statecraft|rule the state|ruling the country|policy|policies|regulations|bureaucracy", "政,治,稅,為政,治國"),
    ("ruler", "king|kings|lord|lords|ruler|rulers|prince|princes|feudal lord|feudal lords|sovereign|monarch|"
              "lords and kings|emperor|duke|ruling class|lord of men", "王,侯王,君,主,人主"),
    ("heaven-earth", "heaven|earth|heaven and earth|cosmos|universe|sky|world-order|heavens", "天地,天,地"),
    ("myriad-things", "ten thousand things|myriad things|myriad|ten thousand|all things|myriad creatures|creatures|"
                      "everything|the world of things|beings of the world|ten thousand creatures", "萬物,物"),
    ("qi", "qi|ch'i|breath|vital breath|vital energy|energy|vital force|breathing|pneuma|ether", "氣,專氣致柔,沖氣"),
    ("embrace-one", "embrace the one|embracing the one|hold to the one|holding to the one|the one|oneness|unity|"
                    "obtaining the one|attaining the one|attained the one|keep to the one", "抱一,得一,守一,一"),
    ("life-death", "death|dying|die|mortality|mortal|longevity|long life|life|immortality|survive|survival|"
                   "nourishing life|nourish life|living long|preserve life|lifespan", "死,生,長生,壽,不死"),
    ("self-body", "body|self|selfless|selflessness|selfishness|selfish|ego|oneself|personal|one's own person|"
                  "self-interest|private interest|my body", "身,私,無私,後其身,自"),
    ("non-contention", "non-contention|not contending|not compete|competition|compete|contend|contention|"
                       "strife|quarrel|rivalry|not striving|no one can contend", "不爭,爭,莫能與之爭"),
    ("fortune", "misfortune|fortune|calamity|disaster|good fortune|bad luck|woe|blessing|blessings|"
                "good and bad luck|reversal of fortune|adversity", "禍,福,禍兮福之所倚"),
    ("being-nonbeing", "being|non-being|nonbeing|existence|presence and absence|have and have-not|something and nothing|"
                       "being and non-being|being and nothingness|nothingness|not-being|there is and there is not", "有,無,有無相生,有生於無"),
    ("beauty-ugly", "beauty|beautiful|ugliness|ugly|good and evil|good and bad|opposites|opposition|dualism|"
                    "polarity|contrast|relativity|relative|mutual arising|mutually produce|mutually generate", "美,惡,善,有無相生,難易相成"),
    ("senses", "senses|sensory|sense pleasures|five colors|five colours|five tones|five flavors|five flavours|"
               "music|sound|sounds|flavor|taste|color|colour|blind|deaf|dull the palate", "五色,五音,五味,聲,音"),
    ("learning", "learning|study|studying|scholarship|scholar|scholars|erudition|book learning|accumulate knowledge|"
                 "gain knowledge|pursuit of learning|pursuit of the dao|cultivate the dao", "學,為學,為道,日益,日損"),
    ("knowing", "knowing|knowledge|know|knows|self-knowledge|knowing oneself|knowing others|understanding|"
                "to know others|discernment of others|those who know", "知,自知,知人,知者"),
    ("clarity", "clarity|clear|enlightened|enlightenment|illumination|bright|brightness|insight|lucidity|"
                "illuminated|light|shining|dazzling|glare", "明,知常曰明,光"),
    ("constancy", "constant|constancy|the constant|eternal|permanent|enduring|unchanging|everlasting|invariable|"
                  "perennial|abiding|always", "常,恆,久"),
    ("longevity-endure", "long-lasting|endure|lasting|last long|longevity of heaven and earth|heaven and earth endure|"
                         "persist|perpetual|everlasting|imperishable", "長久,久,天長地久,長生"),
    ("root", "root|roots|foundation|basis|rooted|deep root|firm root|the base|ground", "根,本,歸根,深根固柢"),
    ("paradox", "crooked|bent|straight|paradox|paradoxical|bending|yield and be preserved|bend and be whole|"
                "hollow and be filled|worn and be renewed|counterintuitive", "曲,全,枉,直,曲則全"),
    ("greatness", "great|greatness|large|huge|vast|grand|immense|big|enormous", "大,大器,大象"),
    ("image-form", "formless|shapeless|shape|image without form|no form|figure without figure|"
                   "imageless|without shape|no image", "象,無象,無狀之狀,形,無物之象"),
    ("elusive", "indistinct|vague|blurry|elusive|shadowy|hazy|invisible|inaudible|beyond perception|three elusives|"
                "unseen|unheard|intangible|cannot be seen|cannot be heard|cannot be grasped|imperceptible|fuzzy", "恍惚,夷,希,微,視之不見,聽之不聞,搏之不得"),
    ("chaos-formed", "something formed from chaos|formed from chaos|primal chaos|chaos|chaotic|undifferentiated|"
                     "something undifferentiated|prior to heaven and earth|before heaven and earth|older than heaven", "有物混成,先天地生,混成"),
    ("four-great", "four great|four greats|four great things|four great powers|the king is great|within the realm", "域中有四大,四大,人法地"),
    ("law-punish", "law|laws|punishment|punishments|penal|prohibition|prohibitions|legal|criminals|robbers|thieves|"
                   "brigands|banditry|theft|crime|criminal|legalism|decrees|edicts|statutes", "法,刑,盜賊,法令,多忌諱"),
    ("people", "people|common people|populace|subjects|masses|peasants|commoners|the folk|ordinary people|"
               "hundred surnames|citizens|the governed|population", "民,百姓"),
    ("minister", "minister|ministers|official|officials|advisor|advisers|adviser|counselor|statesman|"
                 "assisting a ruler|assist the ruler|serving the ruler|court", "臣,以道佐人主者,官"),
    ("achievement", "achievement|accomplish|accomplishment|success|merit|withdraw|retire|withdrawing|retiring|fame|"
                    "reputation|claim credit|taking credit|work done|deed done", "功成身退,功,成功遂事,不居,名"),
    ("excess", "excess|excessive|too much|fullness|extremes|extreme|overfilling|overflowing|filled to the brim|"
               "grasping and filling|surplus|abundance|extravagance|extravagant", "盈,滿,甚,奢,泰,持而盈之"),
    ("blunt-edge", "blunt the edge|blunt the sharpness|sharpness|dust|harmonize with dust|tangles|untie the tangles|"
                   "dull the glare|soften the glare|sharp edge", "挫其銳,解其紛,和其光,同其塵,銳"),
    ("speech", "silence|speech|words|speaking|those who know do not speak|speak|speaks|talk|talkative|eloquent|"
               "beautiful words|few words|sparse words|verbosity|language|saying", "言,知者不言,希言,善言,美言,不言"),
    ("trust", "trust|trustworthy|sincerity|sincere|faith|faithful|honest|honesty|truthful|credibility|good faith|"
              "keeping word|distrust|mistrust", "信,誠,信言不美"),
    ("spirits", "ghost|ghosts|spirits|deities|spirit|gods|divine|numinous|demons|ancestral spirits|supernatural|"
                "manes|daemons", "鬼,神"),
    ("mourning", "funeral|mourning|grief|funerary|victory rites|honor the left|honour the left|left and right|"
                 "mourn|lament|weep|solemn rites|rites of mourning", "喪禮,哀悲,偏將軍,上將軍"),
    ("gates", "gate|gates|door|doors|window|windows|portal|threshold|gateway|entrance", "門,戶,牖,玄牝之門,眾妙之門"),
    ("utility-void", "wheel|hub|spokes|clay|pot|vessel|vessels|utility|usefulness|useful|useless|uselessness|"
                     "the benefit of what is there|use of nothing|use of emptiness|room|walls", "轂,輻,埏埴,器,用,無之以為用,有之以為利"),
    ("infant", "newborn|infant|baby|child|children|childlike|childhood|suckling|innocence|innocent|infancy", "嬰兒,赤子"),
    ("big-small-states", "large state|big country|great state|diplomacy|relations between states|humbling oneself to small states|"
                         "large and small states|interstate|foreign policy|big power|small power|vassal", "大國,小國,下流,以靜勝牡"),
    ("easy-difficult", "details|small things|subtle beginnings|easy|difficulty|difficult|hardship|beginning small|"
                       "first step|journey of a thousand miles|nine-story tower|handle difficulties|small beginnings|"
                       "act before it exists", "難,易,細,圖難於其易,千里之行始於足下,合抱之木,九層之臺"),
    ("ominous", "ominous|auspicious|inauspicious|unlucky|omen|omens|ill-omened|unfortunate|baleful|of ill omen|"
                "bad omen", "不祥,吉,凶,祥,不祥之器"),
    ("killing", "kill|killing|executioner|execute|execution|slaughter|carpenter|hacking|cutting|master executioner|"
                "put to death|death penalty|capital punishment", "殺,司殺者,斲"),
    ("fear-disgrace", "fear|afraid|dread|danger|peril|anxiety|worry|favor and disgrace|favour and disgrace|honor and disgrace|"
                      "disgrace|shame|great trouble|fearful|trepidation|awe", "畏,懼,驚,寵辱,患,大患若身"),
    ("hunting-horses", "hunt|hunting|chariot|chariots|horses|horse|war horses|galloping|racing|sport|pleasure hunt|"
                       "riding", "馳騁田獵,馬,車,走馬以糞"),
    ("wealth", "wealth|gold|jade|treasure|precious|riches|gold and jade|hoarding|accumulate|rare goods|"
               "rare treasures|valuables|goods|money|property|possessions", "金玉,貨,寶,積,難得之貨"),
    ("heart-mind", "heart|mind|heart-mind|thoughts|intention|intent|emotion|emotions|fixed mind|mental|"
                   "mind of the people|opinion", "心,意,無常心,以百姓心為心"),
    ("belly-eye", "belly|stomach|eye|eyes|stuffing|fill the belly|fill the stomach|weaken the ambition|strengthen the bones|"
                  "bones|sinews", "腹,目,為腹不為目,實其腹,強其骨"),
    ("sacrifice", "ancestor|ancestors|ancestral|sacrifice|sacrifices|offerings|generations|descendants|offspring|"
                  "ancestral sacrifices|posterity|lineage|clan", "祭祀,子孫,祖,不輟"),
    ("loss-gain", "loss|lose|diminish|decrease|increase|gain and loss|reduce|reduction|decrease upon decrease|"
                  "losing|diminishment|subtract|subtraction", "損,益,損之又損,失"),
    ("heavens-way", "way of heaven|heaven's way|heavenly dao|bow|stretching a bow|bending a bow|excess and deficiency|"
                    "redistribution|taking from the surplus|supplementing the lacking|heaven's dao|dao of heaven|"
                    "heaven's method|natural balance", "天之道,張弓,損有餘而補不足,不爭而善勝"),
    ("impartial", "impartial|impartiality|partial|partiality|not benevolent|ruthless|indifferent|favorites|"
                  "favoritism|no favorites|unsentimental|detached|even-handed", "不仁,無親,常與善人"),
    ("tolerance", "all-embracing|tolerant|tolerance|royal|kingly|magnanimous|broad-minded|magnanimity|generosity|"
                  "open-minded|accepting|accommodating", "容,公,公乃王,乃天,乃道,乃久"),
    ("great-things", "great square|great vessel|great music|great image|great square has no corners|great vessel is late|"
                     "great form|greatest|latest completed|late to be completed", "大方無隅,大器晚成,大音希聲,大象無形"),
    ("world-beginning", "world's beginning|genesis|beginning of heaven and earth|beginning of the world|"
                        "birth of the world|start of everything", "天地之始,萬物之始,始"),
    ("authentic", "genuine|authentic|false|artificial|hypocrisy|pretense|contrivance|truth|true|real|"
                  "authenticity|deceit|deception|fraud|fakery|affectation", "真,偽,詐"),
    ("naturalness", "natural|naturalness|spontaneous|spontaneity|self-so|self-transformation|of itself|by themselves|"
                    "on their own|self-so-ness|self-organizing|self-ordering|unforced|self-generating", "自然,自化,自正,自富,自樸"),
    ("repay-resentment", "reward|compensate|repay|resentment|grievance|repay hatred with virtue|repay injury with kindness|"
                         "repaying|hatred|enmity|requite|vengeance|revenge|retaliation|retribution", "報怨以德,怨"),
    ("fear-death", "people do not fear death|fear of death|do not fear death|not afraid of death|fearing death|"
                   "dread of death|why threaten them with death|terror of death|cling to life", "不畏死,民不畏死,奈何以死懼之"),
    ("ignorance", "stupid|fool|foolish|simple-minded|dull|ignorant|stupidity|ignorance|bumpkin|rustic|dim|"
                  "confused|muddled|simple|simpleton|rube", "愚,昏,悶,我獨,昏昏"),
    ("center", "center|centre|middle|keeping to the center|midway|keep to the middle|inner|within|interior|moderate|"
               "middle way|the mean", "中,守中,多言數窮"),
    ("high-low", "high|low|base|noble|nobility|humble origins|lowly origins|high and low|exalted|exalt|"
                 "the base is the foundation|rank|status|hierarchy|precedence", "高,下,貴,賤,貴以賤為本"),
    ("village-neighbors", "neighboring state|neighbouring state|neighbors|neighbours|chickens and dogs|boats|rope|knot|"
                          "knotted cords|return to knotted cords|never go to one another|never visit|old age and death|"
                          "boats and carriages|armor and weapons", "鄰國,雞犬,結繩,舟輿,甲兵,老死不相往來"),
    ("road", "path|shortcut|by-ways|byways|broad road|big road|road|roads|highway|great way|great road|track|"
             "detour|footpath|avenue", "大道,徑,夷"),
    ("storm", "storm|windstorm|gale|rain|morning|whirlwind|nature's speech|downpour|squall|tempest|heavy rain|"
              "strong wind|cloudburst|wind and rain", "飄風,驟雨,希言自然"),
    ("depth", "bottomless|unfathomable|deep pool|abyss|depth|depths|deep|fathomless|profundity|deep source|"
              "ancestor of the myriad|like the ancestor", "淵,深,似萬物之宗,湛"),
    ("pervasive", "everywhere|pervades|pervasive|pervading|overflowing|flows left and right|great dao is vast|"
                  "omnipresent|boundless|limitless|inexhaustible|all-pervading|flood|floods|spreads|spreading", "氾,可左右,大道氾兮"),
    ("state-weapons", "fish out of water|sharp weapons of state|state's sharp instruments|state secrets|"
                      "sharp instruments|state power|tools of the state|instruments of government|secret weapons", "魚,淵,國之利器,不可以示人"),
    ("aging", "old age|aging|ageing|elderly|old|vigor|vigour|mature|maturity|strength of youth|prime of life|"
              "grow old|stage of life|youth|decline", "老,壯,物壯則老"),
    ("firm-planting", "well planted|planted firmly|well embraced|firmly rooted|hold fast|cultivating virtue in the body|"
                      "cultivate virtue in oneself|self family village state|cultivation of the self|self-cultivation|"
                      "cultivate in the family|cultivate in the state|cultivate in the world|cultivated", "善建,善抱,不拔,不脫,修之於身"),
    ("courage", "courage|brave|bravery|daring|bold|boldness|valor|valour|audacity|dare|recklessness|"
                "courageous|heroism|reckless", "勇,敢,不敢"),
    ("yin-yang", "yin|yang|shade|backs|embrace yang|carry yin|yin and yang|carrying yin on the back|"
                 "cold and heat|shadow and light|dark and light", "陰,陽,負陰而抱陽"),
    ("male-female-pair", "know the male|hold to the female|white and black|know the white|know the glory|"
                         "know the masculine|keep to the feminine|know the honor|keep the disgrace|know male and female", "知其雄,守其雌,知其白,守其黑"),
    ("softest-hardest", "softest|the softest thing|gallops through the hardest|penetrates the impenetrable|"
                        "wears away|erodes|nothing soft overcomes hard|water wears rock|penetrate|no gap|"
                        "enter where there is no space|enters the seamless", "天下之至柔,馳騁天下之至堅,無有入無間"),
    ("achievement-deed", "when the task is done|when the work is finished|the people say it happened naturally|"
                         "people say we did it ourselves|nobody notices|no one notices the ruler|best ruler|"
                         "best kind of ruler|good leader|highest ruler|best leader", "太上,功成事遂,百姓皆謂我自然"),
    ("harm-benefit", "harm|benefit|beneficial|profit and harm|help|helpful|useful to the world|harmful|"
                     "bring benefit|nourish|nourishes|nurture|nurtures|sustain|sustains", "害,益,利,養,畜,長之育之"),
    ("sharing-giving", "give|giving|give to others|share|sharing|gift|gifts|generous|generosity|bestow|bestows|"
                       "not hoarding|having enough|hoard|hoarding|lavish|grant|helping others", "與,施,不積,既以為人己愈有"),
    ("womb-gate", "womb|root of heaven and earth|gate of the mysterious female|dark female|source of heaven and earth|"
                  "the female gate|mysterious gate|root of the world|dark mystery gate", "玄牝之門,天地根,綿綿若存"),
    ("rich-poor", "rich|poor|poverty|riches|wealthy|prosperity|prosperous|impoverished|destitute|livelihood|"
                  "enrich|enriched|hunger|starve|starvation|famine|hungry", "貧,富,饑,自富"),
    ("weapon-state", "peace|peaceful|conquer without fighting|win without fighting|do not fight|avoid battle|"
                     "victory without battle|good soldiers|skilled warrior|good general|good commander|"
                     "never fight|seek victory|win victory|military victory", "善勝,不爭而善勝,善戰者不怒,善為士者不武"),
    ("home-door", "without going out|without leaving the house|know the world without stepping out|"
                  "know without going|not going out|stay at home|travel far|travels far|the farther one goes|"
                  "leave the door|look out the window|no need to travel", "不出戶知天下,不窺牖見天道,其出彌遠其知彌少"),
    ("heaven-earth-nonbenevolent", "heaven and earth are not benevolent|heaven and earth are ruthless|"
                                   "the sage is not benevolent|treat the people as straw dogs|"
                                   "heaven and earth are impartial", "天地不仁,聖人不仁,以萬物為芻狗,以百姓為芻狗"),
    ("sprout-grow", "grow|growth|sprout|bud|flourish|flourishing|wither|withering|plants|trees|tree|grass|"
                    "branch|branches|leaves|vegetation|blossom|bloom|wilt|dry|dried", "生,長,草木,枯槁,萬物並作"),
    ("sun-moon", "moon|sun|stars|star|rain|dew|sweet dew|clouds|cloud|thunder|lightning|season|seasons|"
                 "sweet rain|cosmic phenomena|weather|nature", "甘露,日月,雨,雲,雷"),
    ("spring-heart", "mind of the sage|sage has no fixed mind|sage's mind|no constant mind|mind of the people|"
                     "sage takes the people's mind|goodness of the good|treat the untrustworthy with trust|"
                     "good to the good|good to the not good|virtue is goodness|virtue is trust", "無常心,以百姓心為心,德善,德信"),
    ("pairs-names", "constant way|constant name|the way that can be spoken|spoken way|can be named|nameable|"
                    "a way that can be walked|walk the way|ways that can be spoken|speakable|unspeakable|"
                    "ineffable|ineffability|can be told|cannot be named|beyond naming|nameless one", "可道,可名,非常道,非常名"),
)

CONCEPTS: tuple[Concept, ...] = tuple(
    Concept(k, tuple(e.split("|")), tuple(c.split(","))) for k, e, c in _RAW
)

_PATTERNS: list[tuple[Concept, re.Pattern]] = []
for _c in CONCEPTS:
    _alts = sorted((re.escape(e).replace(r"\-", r"[\s\-]").replace(r"\ ", r"[\s\-]+") for e in _c.english),
                   key=len, reverse=True)
    _PATTERNS.append((_c, re.compile(r"(?<![a-z'])(?:" + "|".join(_alts) + r")(?:s|es|ed|d|ing|ly)?(?![a-z])")))


def expand(query: str) -> list[ExpandedTerm]:
    """Chinese terms for every concept whose English phrase occurs in ``query`` (lower-cased).

    Weights: 1.0 for the first Chinese term of a concept, 0.8 for the rest; a concept matched by
    a multi-word phrase gets a 1.25 multiplier (a phrase is better evidence than a single word).
    """
    q = query.lower()
    out: list[ExpandedTerm] = []
    seen: set[tuple[str, str]] = set()
    for concept, rx in _PATTERNS:
        best = None
        for m in rx.finditer(q):
            phrase = m.group(0)
            if best is None or len(phrase.split()) > len(best.split()):
                best = phrase
        if best is None:
            continue
        mult = 1.25 if len(re.split(r"[\s\-]+", best)) > 1 else 1.0
        for i, term in enumerate(concept.chinese):
            if (concept.key, term) in seen:
                continue
            seen.add((concept.key, term))
            out.append(ExpandedTerm(term, round((1.0 if i == 0 else 0.8) * mult, 4), concept.key, best))
    return out
