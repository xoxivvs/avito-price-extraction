# -*- coding: utf-8 -*-
import csv,json,re,collections,math

NUM = r'(?:\d{1,4}(?:[ \u00a0\u2009.,:]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)'
NUM_GROUPED = r'(?:\d{1,4}(?:[ \u00a0\u2009.,:]\d{3})+(?:[.,]\d+)?)'
WORDNUM = r'(?:мил(?:л)?ион(?:а|ов)?|мильон(?:а|ов)?|млн|мил(?:л)?|лям(?:ов|а)?|тысяч(?:а|и|у|ей)?|тыщ(?:а|и|у|ч)?|сотк[аиу]|полтинник)'
UNITMAP = [
    (r'млрд|миллиард[а-я]*', 1e9),
    (r'млн\.?|мил(?:л)?ион[а-я]*|мильон[а-я]*|мл\.?|лям[а-я]*', 1e6),
    (r'т\.?\s?р\.?|тр|тыс(?:яч[а-я]*)?\.?|тыщ[а-я]*|тысч[а-я]*|сотк[аиу]|полтинник', 1e3),
]
UNIT = (r'(?:₽|рубл[а-я]*|руб(?:лей|ля|ль)?\.?|рэ|'
        r'т\.?\s?р\.?|тр|'
        r'тыс(?:яч[а-я]*)?\.?|тыщ[а-я]*|тысч[а-я]*|'
        r'кк|'
        r'млрд\.?|миллиард[а-я]*|'
        r'млн\.?|мил(?:л)?ион[а-я]*|мильон[а-я]*|мил[а-я]*|лям[а-я]*|мл\.?|'
        r'к(?![а-я])|т(?![а-я])|р(?![а-я])|м(?![а-я0-9²])|'
        r'дирхам[а-я]*|доллар[а-я]*|бакс[а-я]*|гривен[а-я]*|тенге|сум|лари|фунт[а-я]*|юан[а-я]*|евро|'
        r'€|\$|у\.е\.?)')
CUR = r'(?:₽|рубл[а-я]*|руб(?:лей|ля|ль)?\.?|рэ|дирхам[а-я]*|доллар[а-я]*|бакс[а-я]*|гривен[а-я]*|тенге|сум|лари|фунт[а-я]*|юан[а-я]*|евро|€|\$)'
PER = r'(?:/(?:мес(?:яц)?\.?|час\.?|сутки|день|м2|м²|кв\.?м\.?|кг|шт\.?))?'
EXPR = re.compile(
    r'(?<![\d\w])' + NUM +
    r'(?:\s*'+UNIT+r')?' +
    r'(?:\s+'+NUM+r'(?:\s*'+UNIT+r')?)?' +
    r'(?:\s*'+CUR+r')?' + PER,
    re.I)
RANGE = re.compile(
    r'(?<![\d\w])' + NUM + r'\s*[-–—/]\s*' + NUM +
    r'(?:\s*'+UNIT+r')?(?:\s*'+CUR+r')?' + PER,
    re.I)
EXPR_WORD = re.compile(
    r'(?<![\d\w])' + WORDNUM +
    r'(?:\s+'+NUM+r')?' +
    r'(?:\s*'+UNIT+r')?' +
    r'(?:\s*'+CUR+r')?',
    re.I)
# word numerals
NUMWORDS = r'(?:ноль|один|одна|одну|одного|два|две|двух|три|трёх|трех|четыре|четырёх|пять|пяти|шесть|шести|семь|семи|восемь|восьми|девять|девяти|десять|десяти|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|двадцати|тридцать|тридцати|сорок|сорока|пятьдесят|пятидесяти|шестьдесят|шестидесяти|семьдесят|семидесяти|восемьдесят|восьмидесяти|девяносто|девяноста|сто|ста|двести|двухсот|триста|трёхсот|трехсот|четыреста|четырёхсот|пятьсот|пятисот|шестьсот|шестисот|семьсот|семисот|восемьсот|восьмисот|девятьсот|девятисот|полтора|полторы|полмиллиона|полмиллиона|полцены|пол цены|десятк[аиу]|десятку|пятёрк[аиу]|пятерк[аиу]|трёшк[аиу]|трешк[аиу]|двушк[аиу]|двадцатк[аиу]|полтос|полтинник|сотк[аиу])(?![а-яё])'
WORDEXPR = re.compile(
    r'(?<![\d\w])' + NUMWORDS +
    r'(?:\s+' + NUMWORDS + r'){0,3}' +
    r'(?:\s+' + WORDNUM + r')?' +
    r'(?:\s+' + NUMWORDS + r'){0,2}' +
    r'(?:\s*'+CUR+r')?', re.I)

def _stripsep(tok):
    s=tok.strip().replace('\u00a0',' ').replace('\u2009',' ')
    s=re.sub(r'(?<=\d)[ ](?=\d{3}(?:\D|$))','',s)
    s=s.replace(':','.')
    s=re.sub(r'(?<=\d)\.(?=\d{3}(?:\D|$))','',s)
    s=re.sub(r'(?<=\d)\.(?=\d{3}(?:\D|$))','',s)
    s=s.replace(',','.')
    try: return float(s)
    except:
        m=re.search(r'\d+(?:\.\d+)?',s)
        return float(m.group()) if m else None

def parse_number(tok):
    return _stripsep(tok)

def split_number(tok):
    return re.findall(r'\d{1,4}(?:[ \u00a0\u2009.,:]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?', tok)

def mult_of(s):
    sl=s.lower()
    for pat,m in UNITMAP:
        if re.search(pat,sl): return m
    return None

def norm_value(s):
    sl=s.lower()
    nums=split_number(s)
    vals=[x for x in (parse_number(x) for x in nums) if x is not None]
    if not vals:
        return word_value(sl)
    mult=mult_of(s)
    # special m + number
    if re.search(r'\d\s*м\s*\d', sl):
        return vals[0]*1e6 + vals[1]*1e3
    if len(vals)>=2:
        if re.fullmatch(r'[\d \u00a0\u2009.,:]+', s.strip()):
            v=parse_number(re.sub(r'[ \u00a0\u2009]','',s))
            if v is not None: return v
        # range -> max, scale+number
        if mult and mult>=1e6 and len(vals)>=2:
            return vals[0]*mult + vals[1]*1e3
        return max(vals)*(mult or 1)
    return vals[0]*(mult or 1)

ONES={'ноль':0,'один':1,'одна':1,'одну':1,'одного':1,'два':2,'две':2,'двух':2,'три':3,'трёх':3,'трех':3,
 'четыре':4,'четырёх':4,'пять':5,'пяти':5,'шесть':6,'шести':6,'семь':7,'семи':7,'восемь':8,'восьми':8,
 'девять':9,'девяти':9,'десять':10,'десяти':10,'одиннадцать':11,'двенадцать':12,'тринадцать':13,
 'четырнадцать':14,'пятнадцать':15,'шестнадцать':16,'семнадцать':17,'восемнадцать':18,'девятнадцать':19,
 'двадцать':20,'двадцати':20,'тридцать':30,'тридцати':30,'сорок':40,'сорока':40,'пятьдесят':50,'пятидесяти':50,
 'шестьдесят':60,'шестидесяти':60,'семьдесят':70,'семидесяти':70,'восемьдесят':80,'восьмидесяти':80,
 'девяносто':90,'девяноста':90,'сто':100,'ста':100,'двести':200,'двухсот':200,'триста':300,'трёхсот':300,
 'трехсот':300,'четыреста':400,'четырёхсот':400,'пятьсот':500,'пятисот':500,'шестьсот':600,'шестисот':600,
 'семьсот':700,'семисот':700,'восемьсот':800,'восьмисот':800,'девятьсот':900,'девятисот':900,
 'десятка':10,'десятку':10,'пятёрка':5,'пятерка':5,'трёшка':3,'трешка':3,'двушка':2,'двадцатка':20,'полтос':50,'полтинник':50,'сотка':100,'сотку':100,
 'полтора':1.5,'полторы':1.5,'полмиллиона':5e5,'полцены':0.5,'пол':0.5}

def word_value(sl):
    toks=re.findall(NUMWORDS+r'|'+WORDNUM, sl, re.I)
    if not toks: return None
    total=0.0; cur=0.0; mult=1.0
    for tk in toks:
        tl=tk.lower()
        if tl in ONES:
            cur+=ONES[tl]
        elif re.match(r'мил|млн|лям|мильон',tl):
            cur=(cur or 1)*1e6; total+=cur; cur=0
        elif re.match(r'тысяч|тыщ|тысч|сотк|полтинник',tl):
            cur=(cur or 1)*1e3; total+=cur; cur=0
        elif re.match(r'полцены',tl):
            total+=0.5
    return (total+cur) if (total or cur) else None

def _variants(text, start, base):
    out=[base]
    b=base
    if b.endswith('.'):
        out.append(b[:-1])
    # optional trailing максимум / максим
    rest=text[start+len(base):start+len(base)+20]
    m=re.match(r'\s*(максимум|максим|макс)\b',rest,re.I)
    if m:
        out.append(base+m.group(0))
    m=re.match(r'\s*\+\s*(ку|счетчики|коммуналк[а-я]*)',rest,re.I)
    if m:
        out.append(base+m.group(0))
    m=re.match(r'\s+в\s+(месяц|час|сутки|день|год|кв\.?\s?м\.?|м2|м²)',rest,re.I)
    if m:
        out.append(base+m.group(0))
    # dedupe preserve
    seen=set(); res=[]
    for x in out:
        x=x.strip()
        if x and x not in seen:
            seen.add(x); res.append(x)
    return res

def candidates(text):
    out=[]
    for rx in (EXPR, RANGE, EXPR_WORD, WORDEXPR):
        for m in rx.finditer(text):
            base=m.group().strip()
            base=re.sub(r'[?!,]+$','',base).strip()
            if not base: continue
            if re.search(r'[\n\r\t]', base): continue
            if not re.search(r'\d|'+NUMWORDS+r'|'+WORDNUM,base,re.I): continue
            for v in _variants(text,m.start(),base):
                out.append((m.start(),v))
    # dedupe
    out=sorted(set(out))
    return out

def load(f):
    return list(csv.DictReader(open(f,encoding='utf-8')))
