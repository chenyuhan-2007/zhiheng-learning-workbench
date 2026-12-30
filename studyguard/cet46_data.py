from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from .config import PAIRS_PATH


@dataclass(frozen=True)
class CETGroup:
    group_id: str
    reference: str
    consistent: tuple[str, ...]
    conflicts: tuple[tuple[str, str], ...]


CET_GROUPS: list[CETGroup] = [
    CETGroup(
        "cet01",
        "[词汇] abandon | /əˈbændən/ | v. | 放弃；抛弃 | 搭配：abandon a plan | 例句：He abandoned the plan.",
        (
            "[词汇] abandon | /əˈbændən/ | v. | 放弃；舍弃 | 搭配：abandon hope | 例句：They abandoned the idea.",
            "[词汇] abandon | /əˈbændən/ | v. | 抛弃；遗弃 | 搭配：abandon a plan | 例句：He abandoned the plan.",
        ),
        (
            ("词性变化", "[词汇] abandon | /əˈbændən/ | adj. | 放弃；抛弃 | 搭配：abandon a plan | 例句：He abandoned the plan."),
            ("概念或关键词变化", "[词汇] abandon | /əˈbændən/ | v. | 保留；坚持 | 搭配：abandon a plan | 例句：He abandoned the plan."),
            ("否定词变化", "[词汇] abandon | /əˈbændən/ | v. | 不放弃；坚持 | 搭配：abandon a plan | 例句：He abandoned the plan."),
            ("搭配或介词变化", "[词汇] abandon | /əˈbændən/ | v. | 放弃；抛弃 | 搭配：abandon to do sth. | 例句：He abandoned the plan."),
        ),
    ),
    CETGroup(
        "cet02",
        "[搭配] be accustomed to doing sth. | - | phrase | 习惯于做某事 | 结构：be accustomed to + V-ing | 例句：She is accustomed to getting up early.",
        (
            "[搭配] be accustomed to doing sth. | - | phrase | 习惯于做某事 | 结构：be accustomed to + 动词-ing | 例句：She is used to getting up early.",
            "[搭配] be accustomed to doing sth. | - | phrase | 习惯于做某事 | 结构：be accustomed to + V-ing | 例句：He is accustomed to working late.",
        ),
        (
            ("搭配或介词变化", "[搭配] be accustomed to doing sth. | - | phrase | 习惯于做某事 | 结构：be accustomed to + 动词原形 | 例句：She is accustomed to get up early."),
            ("搭配或介词变化", "[搭配] be accustomed with doing sth. | - | phrase | 习惯于做某事 | 结构：be accustomed with + V-ing | 例句：She is accustomed to getting up early."),
            ("概念或关键词变化", "[搭配] be accustomed to doing sth. | - | phrase | 不习惯做某事 | 结构：be accustomed to + V-ing | 例句：She is accustomed to getting up early."),
            ("词性变化", "[搭配] be accustomed to doing sth. | - | v. | 习惯于做某事 | 结构：be accustomed to + V-ing | 例句：She is accustomed to getting up early."),
        ),
    ),
    CETGroup(
        "cet03",
        "[搭配] look forward to doing sth. | - | phrase | 期待做某事 | 结构：look forward to + V-ing | 例句：I look forward to hearing from you.",
        (
            "[搭配] look forward to doing sth. | - | phrase | 盼望做某事 | 结构：look forward to + 动名词 | 例句：We look forward to seeing you.",
            "[搭配] look forward to doing sth. | - | phrase | 期待；盼望做某事 | 结构：look forward to + V-ing | 例句：They look forward to visiting Beijing.",
        ),
        (
            ("搭配或介词变化", "[搭配] look forward to do sth. | - | phrase | 期待做某事 | 结构：look forward to + 动词原形 | 例句：I look forward to hear from you."),
            ("搭配或介词变化", "[搭配] look forward for doing sth. | - | phrase | 期待做某事 | 结构：look forward for + V-ing | 例句：I look forward to hearing from you."),
            ("否定词变化", "[搭配] look forward to doing sth. | - | phrase | 不期待做某事 | 结构：look forward to + V-ing | 例句：I look forward to hearing from you."),
            ("概念或关键词变化", "[搭配] look back to doing sth. | - | phrase | 期待做某事 | 结构：look back to + V-ing | 例句：I look forward to hearing from you."),
        ),
    ),
    CETGroup(
        "cet04",
        "[语法] The number of + 复数名词 | - | grammar | 表示“……的数量”，作主语时谓语动词用单数 | 规则：The number of students is increasing. | 例句：The number of students is increasing.",
        (
            "[语法] The number of + 复数名词 | - | grammar | 表示“……的数量”，作主语时谓语用单数 | 规则：The number of students is increasing. | 例句：The number of books is growing.",
            "[语法] The number of + 复数名词 | - | grammar | “……的数量”，谓语动词采用单数形式 | 规则：The number of students is increasing. | 例句：The number of students is increasing.",
        ),
        (
            ("语法形式变化", "[语法] The number of + 复数名词 | - | grammar | 表示“……的数量”，作主语时谓语动词用复数 | 规则：The number of students are increasing. | 例句：The number of students is increasing."),
            ("概念或关键词变化", "[语法] A number of + 复数名词 | - | grammar | 表示“……的数量”，作主语时谓语动词用单数 | 规则：The number of students is increasing. | 例句：The number of students is increasing."),
            ("否定词变化", "[语法] The number of + 复数名词 | - | grammar | 表示“……的数量”，作主语时谓语动词不用单数 | 规则：The number of students is increasing. | 例句：The number of students is increasing."),
            ("语法形式变化", "[语法] The number of + 单数名词 | - | grammar | 表示“……的数量”，作主语时谓语动词用单数 | 规则：The number of student is increasing. | 例句：The number of students is increasing."),
        ),
    ),
    CETGroup(
        "cet05",
        "[语法] a number of + 复数名词 | - | grammar | 表示“许多……”，作主语时谓语动词用复数 | 规则：A number of students are waiting outside. | 例句：A number of students are waiting outside.",
        (
            "[语法] a number of + 复数名词 | - | grammar | 表示“许多……”，作主语时谓语用复数 | 规则：A number of students are waiting outside. | 例句：A number of books are missing.",
            "[语法] a number of + 复数名词 | - | grammar | 意为“许多……”，谓语动词采用复数形式 | 规则：A number of students are waiting outside. | 例句：A number of students are waiting outside.",
        ),
        (
            ("语法形式变化", "[语法] a number of + 复数名词 | - | grammar | 表示“许多……”，作主语时谓语动词用单数 | 规则：A number of students is waiting outside. | 例句：A number of students are waiting outside."),
            ("概念或关键词变化", "[语法] the number of + 复数名词 | - | grammar | 表示“许多……”，作主语时谓语动词用复数 | 规则：A number of students are waiting outside. | 例句：A number of students are waiting outside."),
            ("否定词变化", "[语法] a number of + 复数名词 | - | grammar | 表示“几乎没有……”，作主语时谓语动词用复数 | 规则：A number of students are waiting outside. | 例句：A number of students are waiting outside."),
            ("语法形式变化", "[语法] a number of + 单数名词 | - | grammar | 表示“许多……”，作主语时谓语动词用复数 | 规则：A number of student are waiting outside. | 例句：A number of students are waiting outside."),
        ),
    ),
    CETGroup(
        "cet06",
        "[句型] It is + adj. + for sb. + to do sth. | - | sentence pattern | 表示“对某人来说做某事是……的” | 结构：It is important for students to take notes. | 例句：It is important for students to take notes.",
        (
            "[句型] It is + adj. + for sb. + to do sth. | - | sentence pattern | 表示“对某人来说做某事是……的” | 结构：It is necessary for us to review regularly. | 例句：It is important for students to take notes.",
            "[句型] It is + adj. + for sb. + to do sth. | - | sentence pattern | 意为“对某人而言做某事是……的” | 结构：It is important for students to take notes. | 例句：It is difficult for him to finish the task.",
        ),
        (
            ("搭配或介词变化", "[句型] It is + adj. + of sb. + to do sth. | - | sentence pattern | 表示“对某人来说做某事是……的” | 结构：It is important of students to take notes. | 例句：It is important for students to take notes."),
            ("词性变化", "[句型] It is + adj. + for sb. + to do sth. | - | noun | 表示“对某人来说做某事是……的” | 结构：It is important for students to take notes. | 例句：It is important for students to take notes."),
            ("概念或关键词变化", "[句型] It is + adj. + for sb. + to do sth. | - | sentence pattern | 表示“某人做某事是不可能的” | 结构：It is important for students to take notes. | 例句：It is important for students to take notes."),
            ("否定词变化", "[句型] It is + adj. + for sb. + not to do sth. | - | sentence pattern | 表示“对某人来说做某事是……的” | 结构：It is important for students not to take notes. | 例句：It is important for students to take notes."),
        ),
    ),
    CETGroup(
        "cet07",
        "[词汇] affect | /əˈfekt/ | v. | 影响 | 搭配：affect the result | 例句：The weather affected the result.",
        (
            "[词汇] affect | /əˈfekt/ | v. | 对……产生影响 | 搭配：affect the result | 例句：The change affected the result.",
            "[词汇] affect | /əˈfekt/ | v. | 影响；作用于 | 搭配：affect the result | 例句：The weather affected the result.",
        ),
        (
            ("词性变化", "[词汇] affect | /əˈfekt/ | n. | 影响 | 搭配：affect the result | 例句：The weather affected the result."),
            ("概念或关键词变化", "[词汇] affect | /əˈfekt/ | v. | 效果；结果 | 搭配：affect the result | 例句：The weather affected the result."),
            ("搭配或介词变化", "[词汇] affect | /əˈfekt/ | v. | 影响 | 搭配：affect on the result | 例句：The weather affected the result."),
            ("否定词变化", "[词汇] affect | /əˈfekt/ | v. | 不影响 | 搭配：affect the result | 例句：The weather affected the result."),
        ),
    ),
    CETGroup(
        "cet08",
        "[词汇] economic | /ˌiːkəˈnɒmɪk/ | adj. | 经济的；经济方面的 | 搭配：economic development | 例句：The country has achieved economic growth.",
        (
            "[词汇] economic | /ˌiːkəˈnɒmɪk/ | adj. | 与经济有关的 | 搭配：economic development | 例句：Economic growth is important.",
            "[词汇] economic | /ˌiːkəˈnɒmɪk/ | adj. | 经济上的；经济领域的 | 搭配：economic development | 例句：The country has achieved economic growth.",
        ),
        (
            ("概念或关键词变化", "[词汇] economic | /ˌiːkəˈnɒmɪk/ | adj. | 节约的；经济实惠的 | 搭配：economic development | 例句：The country has achieved economic growth."),
            ("词性变化", "[词汇] economic | /ˌiːkəˈnɒmɪk/ | n. | 经济的；经济方面的 | 搭配：economic development | 例句：The country has achieved economic growth."),
            ("否定词变化", "[词汇] economic | /ˌiːkəˈnɒmɪk/ | adj. | 非经济的；与经济无关的 | 搭配：economic development | 例句：The country has achieved economic growth."),
            ("搭配或介词变化", "[词汇] economic | /ˌiːkəˈnɒmɪk/ | adj. | 经济的；经济方面的 | 搭配：economic to develop | 例句：The country has achieved economic growth."),
        ),
    ),
    CETGroup(
        "cet09",
        "[词汇] considerable | /kənˈsɪdərəbl/ | adj. | 相当大的；可观的 | 搭配：considerable progress | 例句：They have made considerable progress.",
        (
            "[词汇] considerable | /kənˈsɪdərəbl/ | adj. | 数量相当大的 | 搭配：considerable progress | 例句：They have made considerable progress.",
            "[词汇] considerable | /kənˈsɪdərəbl/ | adj. | 可观的；相当大的 | 搭配：considerable progress | 例句：The project required considerable effort.",
        ),
        (
            ("概念或关键词变化", "[词汇] considerable | /kənˈsɪdərəbl/ | adj. | 体贴的；考虑周到的 | 搭配：considerable progress | 例句：They have made considerable progress."),
            ("词性变化", "[词汇] considerable | /kənˈsɪdərəbl/ | adv. | 相当大的；可观的 | 搭配：considerable progress | 例句：They have made considerable progress."),
            ("否定词变化", "[词汇] considerable | /kənˈsɪdərəbl/ | adj. | 微不足道的 | 搭配：considerable progress | 例句：They have made considerable progress."),
            ("搭配或介词变化", "[词汇] considerable | /kənˈsɪdərəbl/ | adj. | 相当大的；可观的 | 搭配：considerable to progress | 例句：They have made considerable progress."),
        ),
    ),
    CETGroup(
        "cet10",
        "[词汇] raise | /reɪz/ | v. | 举起；提高；筹集 | 搭配：raise awareness | 例句：The school raised money for charity.",
        (
            "[词汇] raise | /reɪz/ | v. | 提高；增加；筹集 | 搭配：raise awareness | 例句：They raised money for the project.",
            "[词汇] raise | /reɪz/ | v. | 举起；抬高；募集 | 搭配：raise awareness | 例句：Please raise your hand.",
        ),
        (
            ("词性变化", "[词汇] raise | /reɪz/ | n. | 举起；提高；筹集 | 搭配：raise awareness | 例句：The school raised money for charity."),
            ("概念或关键词变化", "[词汇] raise | /reɪz/ | v. | 上升；起立 | 搭配：raise awareness | 例句：The school raised money for charity."),
            ("否定词变化", "[词汇] raise | /reɪz/ | v. | 降低；减少 | 搭配：raise awareness | 例句：The school raised money for charity."),
            ("搭配或介词变化", "[词汇] raise | /reɪz/ | v. | 举起；提高；筹集 | 搭配：raise to awareness | 例句：The school raised money for charity."),
        ),
    ),
    CETGroup(
        "cet11",
        "[词汇] lie | /laɪ/ | v. | 躺；位于；在于 | 搭配：lie down | 例句：The village lies in the mountains.",
        (
            "[词汇] lie | /laɪ/ | v. | 躺下；坐落于 | 搭配：lie down | 例句：The town lies near the river.",
            "[词汇] lie | /laɪ/ | v. | 处于；位于 | 搭配：lie down | 例句：The village lies in the mountains.",
        ),
        (
            ("概念或关键词变化", "[词汇] lie | /laɪ/ | v. | 放置；产卵 | 搭配：lie down | 例句：The village lies in the mountains."),
            ("词性变化", "[词汇] lie | /laɪ/ | adj. | 躺；位于；在于 | 搭配：lie down | 例句：The village lies in the mountains."),
            ("否定词变化", "[词汇] lie | /laɪ/ | v. | 不位于；不在 | 搭配：lie down | 例句：The village lies in the mountains."),
            ("搭配或介词变化", "[词汇] lie | /laɪ/ | v. | 躺；位于；在于 | 搭配：lie to down | 例句：The village lies in the mountains."),
        ),
    ),
    CETGroup(
        "cet12",
        "[语法] despite + 名词/代词/动名词 | - | grammar | 表示“尽管”，后接名词性成分 | 例句：Despite the bad weather, they continued the game.",
        (
            "[语法] despite + 名词/代词/动名词 | - | grammar | 意为“尽管”，后面接名词性成分 | 例句：Despite the heavy rain, they went out.",
            "[语法] despite + 名词/代词/动名词 | - | grammar | 表示让步关系，后接名词或动名词 | 例句：Despite the bad weather, they continued the game.",
        ),
        (
            ("语法形式变化", "[语法] despite + 名词/代词/动名词 | - | grammar | 表示“尽管”，后面接完整句子 | 例句：Despite the weather was bad, they continued the game."),
            ("概念或关键词变化", "[语法] despite + 名词/代词/动名词 | - | grammar | 表示“因为”，后接名词性成分 | 例句：Despite the bad weather, they continued the game."),
            ("否定词变化", "[语法] despite + 名词/代词/动名词 | - | grammar | 不表示让步关系，后接名词性成分 | 例句：Despite the bad weather, they continued the game."),
            ("搭配或介词变化", "[语法] despite of + 名词/代词/动名词 | - | grammar | 表示“尽管”，后接名词性成分 | 例句：Despite of the bad weather, they continued the game."),
        ),
    ),
    CETGroup(
        "cet13",
        "[语法] neither A nor B | - | grammar | 连接两个主语时，谓语通常与靠近的B保持一致 | 规则：Neither the students nor the teacher is responsible. | 例句：Neither he nor I am satisfied.",
        (
            "[语法] neither A nor B | - | grammar | 连接两个主语时，谓语采用就近原则，与B一致 | 规则：Neither the students nor the teacher is responsible. | 例句：Neither he nor I am satisfied.",
            "[语法] neither A nor B | - | grammar | 作主语时，谓语动词遵循就近原则 | 规则：Neither the teacher nor the students are responsible. | 例句：Neither he nor I am satisfied.",
        ),
        (
            ("语法形式变化", "[语法] neither A nor B | - | grammar | 连接两个主语时，谓语总是使用复数 | 规则：Neither he nor I are satisfied. | 例句：Neither he nor I are satisfied."),
            ("语法形式变化", "[语法] neither A nor B | - | grammar | 连接两个主语时，谓语始终与A保持一致 | 规则：Neither the students nor the teacher are responsible. | 例句：Neither the students nor the teacher are responsible."),
            ("概念或关键词变化", "[语法] either A or B | - | grammar | 连接两个主语时，谓语通常与靠近的B保持一致 | 规则：Neither the students nor the teacher is responsible. | 例句：Neither he nor I am satisfied."),
            ("否定词变化", "[语法] neither A nor B | - | grammar | 连接两个主语时不采用就近原则 | 规则：Neither the students nor the teacher is responsible. | 例句：Neither he nor I am satisfied."),
        ),
    ),
    CETGroup(
        "cet14",
        "[语法] No sooner ... than ... | - | grammar | 表示“一……就……”，no sooner后的主句常用部分倒装 | 规则：No sooner had he arrived than the meeting began. | 例句：No sooner had she left than it began to rain.",
        (
            "[语法] No sooner ... than ... | - | grammar | 表示“一……就……”，no sooner后的主句常用部分倒装 | 规则：No sooner had he arrived than the meeting began. | 例句：No sooner had he arrived than the meeting started.",
            "[语法] No sooner ... than ... | - | grammar | 意为“一……就……”，主句使用部分倒装 | 规则：No sooner had she left than it began to rain. | 例句：No sooner had she left than it began to rain.",
        ),
        (
            ("搭配或介词变化", "[语法] No sooner ... when ... | - | grammar | 表示“一……就……”，no sooner后的主句常用部分倒装 | 规则：No sooner had he arrived when the meeting began. | 例句：No sooner had she left than it began to rain."),
            ("语法形式变化", "[语法] No sooner ... than ... | - | grammar | 表示“一……就……”，主句不使用倒装 | 规则：No sooner he had arrived than the meeting began. | 例句：No sooner she had left than it began to rain."),
            ("概念或关键词变化", "[语法] No sooner ... than ... | - | grammar | 表示“直到……才……”，主句常用部分倒装 | 规则：No sooner had he arrived than the meeting began. | 例句：No sooner had she left than it began to rain."),
            ("否定词变化", "[语法] No sooner ... than ... | - | grammar | 表示“一……就……”，主句不使用否定结构 | 规则：No sooner had he arrived than the meeting began. | 例句：No sooner had she left than it began to rain."),
        ),
    ),
    CETGroup(
        "cet15",
        "[语法] Hardly ... when ... | - | grammar | 表示“几乎一……就……”，hardly位于句首时主句部分倒装 | 规则：Hardly had he entered when the phone rang. | 例句：Hardly had she sat down when the bell rang.",
        (
            "[语法] Hardly ... when ... | - | grammar | 意为“几乎一……就……”，hardly置句首时主句部分倒装 | 规则：Hardly had he entered when the phone rang. | 例句：Hardly had she sat down when the bell rang.",
            "[语法] Hardly ... when ... | - | grammar | 表示“刚……就……”，句首hardly后使用部分倒装 | 规则：Hardly had he entered when the phone rang. | 例句：Hardly had he entered when the phone rang.",
        ),
        (
            ("搭配或介词变化", "[语法] Hardly ... than ... | - | grammar | 表示“几乎一……就……”，hardly位于句首时主句部分倒装 | 规则：Hardly had he entered than the phone rang. | 例句：Hardly had she sat down when the bell rang."),
            ("语法形式变化", "[语法] Hardly ... when ... | - | grammar | 表示“几乎一……就……”，hardly位于句首时主句不倒装 | 规则：Hardly he had entered when the phone rang. | 例句：Hardly she had sat down when the bell rang."),
            ("概念或关键词变化", "[语法] Hardly ... when ... | - | grammar | 表示“因为……所以……”，hardly位于句首时主句部分倒装 | 规则：Hardly had he entered when the phone rang. | 例句：Hardly had she sat down when the bell rang."),
            ("否定词变化", "[语法] Hardly ... when ... | - | grammar | 表示“一……就……”，该结构不含否定意义 | 规则：Hardly had he entered when the phone rang. | 例句：Hardly had she sat down when the bell rang."),
        ),
    ),
    CETGroup(
        "cet16",
        "[句型] the + 比较级 ..., the + 比较级 ... | - | sentence pattern | 表示“越……，就越……” | 例句：The more you practice, the better you will become.",
        (
            "[句型] the + 比较级 ..., the + 比较级 ... | - | sentence pattern | 意为“越……，就越……” | 例句：The harder you work, the more progress you will make.",
            "[句型] the + 比较级 ..., the + 比较级 ... | - | sentence pattern | 表示两个变化程度同步增加 | 例句：The more you practice, the better you will become.",
        ),
        (
            ("语法形式变化", "[句型] the + 原级 ..., the + 比较级 ... | - | sentence pattern | 表示“越……，就越……” | 例句：The more you practice, the better you will become."),
            ("比较符号变化", "[句型] more + 比较级 ..., the + 比较级 ... | - | sentence pattern | 表示“越……，就越……” | 例句：The more you practice, the better you will become."),
            ("否定词变化", "[句型] the + 比较级 ..., the + 比较级 ... | - | sentence pattern | 表示“越……，反而越不……” | 例句：The more you practice, the better you will become."),
            ("概念或关键词变化", "[句型] the + 最高级 ..., the + 最高级 ... | - | sentence pattern | 表示“越……，就越……” | 例句：The more you practice, the better you will become."),
        ),
    ),
    CETGroup(
        "cet17",
        "[语法] suggest + (that) sb. (should) do sth. | - | grammar | 表示“建议某人做某事”，从句谓语常用(should)+动词原形 | 例句：The teacher suggested that we review the notes.",
        (
            "[语法] suggest + (that) sb. (should) do sth. | - | grammar | 表示“建议某人做某事”，从句谓语使用(should)+动词原形 | 例句：He suggested that we should take notes.",
            "[语法] suggest + (that) sb. (should) do sth. | - | grammar | 意为“建议某人做某事”，宾语从句采用虚拟语气 | 例句：The teacher suggested that we review the notes.",
        ),
        (
            ("语法形式变化", "[语法] suggest + (that) sb. (should) do sth. | - | grammar | 表示“建议某人做某事”，从句谓语使用to do | 例句：The teacher suggested that we to review the notes."),
            ("语法形式变化", "[语法] suggest + (that) sb. (should) do sth. | - | grammar | 表示“建议某人做某事”，从句谓语必须使用过去式 | 例句：The teacher suggested that we reviewed the notes."),
            ("概念或关键词变化", "[语法] suggest + (that) sb. (should) do sth. | - | grammar | 表示“命令某人做某事”，从句谓语常用(should)+动词原形 | 例句：The teacher suggested that we review the notes."),
            ("否定词变化", "[语法] suggest + (that) sb. (should) not do sth. | - | grammar | 表示“建议某人做某事”，从句谓语常用(should)+动词原形 | 例句：The teacher suggested that we review the notes."),
        ),
    ),
    CETGroup(
        "cet18",
        "[搭配] be worth doing sth. | - | phrase | 表示“值得做某事”，worth后接动名词 | 结构：be worth + V-ing | 例句：The book is worth reading.",
        (
            "[搭配] be worth doing sth. | - | phrase | 意为“值得做某事”，worth后使用动名词 | 结构：be worth + 动词-ing | 例句：This film is worth watching.",
            "[搭配] be worth doing sth. | - | phrase | 表示“值得做”，后接V-ing形式 | 结构：be worth + V-ing | 例句：The book is worth reading.",
        ),
        (
            ("搭配或介词变化", "[搭配] be worth to do sth. | - | phrase | 表示“值得做某事”，worth后接动词不定式 | 结构：be worth + to do | 例句：The book is worth to read."),
            ("搭配或介词变化", "[搭配] be worthy doing sth. | - | phrase | 表示“值得做某事”，后接动名词 | 结构：be worthy + V-ing | 例句：The book is worth reading."),
            ("否定词变化", "[搭配] be not worth doing sth. | - | phrase | 表示“值得做某事”，worth后接动名词 | 结构：be worth + V-ing | 例句：The book is worth reading."),
            ("概念或关键词变化", "[搭配] be worth doing sth. | - | phrase | 表示“不值得做某事”，worth后接动名词 | 结构：be worth + V-ing | 例句：The book is worth reading."),
        ),
    ),
    CETGroup(
        "cet19",
        "[搭配] provide sb. with sth. / provide sth. for sb. | - | phrase | 表示为某人提供某物 | 结构：provide sb. with sth.; provide sth. for sb. | 例句：The school provides students with free books.",
        (
            "[搭配] provide sb. with sth. / provide sth. for sb. | - | phrase | 表示向某人提供某物 | 结构：provide sb. with sth.; provide sth. for sb. | 例句：They provided us with useful information.",
            "[搭配] provide sb. with sth. / provide sth. for sb. | - | phrase | 意为“为某人提供某物” | 结构：provide sb. with sth.; provide sth. for sb. | 例句：The school provides students with free books.",
        ),
        (
            ("搭配或介词变化", "[搭配] provide sb. to sth. / provide sth. with sb. | - | phrase | 表示为某人提供某物 | 结构：provide sb. to sth.; provide sth. with sb. | 例句：The school provides students with free books."),
            ("搭配或介词变化", "[搭配] provide sb. for sth. / provide sth. with sb. | - | phrase | 表示为某人提供某物 | 结构：provide sb. for sth.; provide sth. with sb. | 例句：The school provides students with free books."),
            ("否定词变化", "[搭配] provide sb. with sth. / provide sth. for sb. | - | phrase | 表示不为某人提供某物 | 结构：provide sb. with sth.; provide sth. for sb. | 例句：The school provides students with free books."),
            ("概念或关键词变化", "[搭配] offer sb. for sth. / offer sth. with sb. | - | phrase | 表示为某人提供某物 | 结构：provide sb. with sth.; provide sth. for sb. | 例句：The school provides students with free books."),
        ),
    ),
    CETGroup(
        "cet20",
        "[语法] Not only ... but also ... | - | grammar | 连接并列成分；not only位于句首连接分句时，前一分句常用部分倒装 | 例句：Not only did he finish the task, but he also helped others.",
        (
            "[语法] Not only ... but also ... | - | grammar | 连接并列成分；not only置于句首连接分句时，前一分句常用部分倒装 | 例句：Not only did she pass the exam, but she also got a high score.",
            "[语法] Not only ... but also ... | - | grammar | 表示“不仅……而且……”；not only在句首时常用部分倒装 | 例句：Not only did he finish the task, but he also helped others.",
        ),
        (
            ("语法形式变化", "[语法] Not only ... but also ... | - | grammar | not only位于句首时前一分句不使用倒装 | 例句：Not only he finished the task, but he also helped others."),
            ("概念或关键词变化", "[语法] Not only ... but also ... | - | grammar | 表示“既不……也不……”；not only在句首时常用部分倒装 | 例句：Not only did he finish the task, but he also helped others."),
            ("否定词变化", "[语法] Not only ... but also ... | - | grammar | 连接并列成分时不表示递进关系 | 例句：Not only did he finish the task, but he also helped others."),
            ("搭配或介词变化", "[语法] Not only ... but as well ... | - | grammar | 连接并列成分；not only位于句首连接分句时，前一分句常用部分倒装 | 例句：Not only did he finish the task, but he also helped others."),
        ),
    ),
]


def _split_for_group(index: int, total: int) -> str:
    if index < int(total * 0.7):
        return "train"
    if index < int(total * 0.85):
        return "dev"
    return "test"


def build_pairs_dataframe(groups: Iterable[CETGroup] = CET_GROUPS) -> pd.DataFrame:
    group_list = list(groups)
    rows: list[dict[str, object]] = []
    for index, group in enumerate(group_list):
        split = _split_for_group(index, len(group_list))
        for note in group.consistent:
            rows.append(
                {
                    "group_id": group.group_id,
                    "textbook": group.reference,
                    "note": note,
                    "label": 0,
                    "diff_type": "语义一致",
                    "split": split,
                }
            )
        for diff_type, note in group.conflicts:
            rows.append(
                {
                    "group_id": group.group_id,
                    "textbook": group.reference,
                    "note": note,
                    "label": 1,
                    "diff_type": diff_type,
                    "split": split,
                }
            )
    return pd.DataFrame(rows)


def write_pairs_csv(path=PAIRS_PATH) -> pd.DataFrame:
    frame = build_pairs_dataframe()
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return frame
