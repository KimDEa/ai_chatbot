# 패키지 임포트
import ollama
import json
import os
import pandas as pd
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import time
from pathlib import Path

load_dotenv()

# pydantic으로 넷플릭스 데이터 카테고리별로 정확한 데이터타입 강제 선언(field description으로 간단하게 gemini용 규칙 작성)
class SearchQuery(BaseModel):
    type: str | None = Field(
        description="Movie 또는 TV Show"
    )
    title: str | None = Field(
        description="영화제목. 없으면 None"
    )
    director: list[str] = Field(
        description="영화 혹은 TV Show 감독이름. 없으면 빈리스트"
    )
    cast: list[str] = Field(
        description="출연진 이름. 없으면 빈리스트"
    )
    country: str | None = Field(
        description="국가명. 없으면 None"
    )
    release_year: list[int] = Field(
        description="예를들어 2000's이면 2000, 2009를 숫자가 작은순으로 리스트에 저장. 연도가 하나만 있다면 하나만 저장"
    )
    '''year_from: int | None = Field(
        description=""
    )
    year_to: int | None = Field(
        description=""
    )'''
    listed_in: list[str] = Field(
        description="장르. 없다면 빈리스트"
    )

# 변수 선언
class ChatBot:
    N_PATH = "/Users/d.h/dev/ai_chatbot/data_file/netflix_titles.csv" # 넷플릭스 데이터 파일 경로
    DESC_NPY_PATH = "/Users/d.h/dev/ai_chatbot/data_file/netflix_desctiption.npy" # 줄거리 벡터화.npy파일 경로
    NORM_PATH = "/Users/d.h/dev/ai_chatbot/output/netflix_vec.json" # 줄거리, 입력 코사인유사도 데이터 파일 경로
    PD_PATH = "/Users/d.h/dev/ai_chatbot/output/netflix_pd.json" # 필터검색 결과 파일 경로

    API_KEY = os.environ["GEMINI_API_KEY"]
    MODEL = "bge-m3"
    BATCH = 100

    # 한번만 생성하면 충분한것들 클래스 생성자에 선언
    def __init__(self):
        self.df = pd.read_csv(ChatBot.N_PATH)
        self.df = self.df.fillna("Unknown")
        self.df_desc = self.df["description"].tolist()
        self.ids = self.df["show_id"].tolist()

        self.genres = sorted(
            self.df["listed_in"].str.split(',').explode().str.strip().unique()
        )

        self.client = genai.Client(api_key=ChatBot.API_KEY)
        # self.df_by_id = self.df.set_index("show_id", drop=False)

# 사용자 입력을 gemini api로 알맞은 키워드로 분류
    def call_gemini(self, user_input):
        propmt = (
            f'''너의 역활은 넷플릭스 데이터를 이용해 사용자가 입력을 하면 {user_input}으로 넷플릭스 카테고리에 맞는 키워드를 넣어주는 역활이야
            장르부분은 분류할게 있다면 {self.genres}형식으로 바꿔서 넣어줘.'''
        )

        for t in range(3):
            try:
                response = self.client.models.generate_content(
                    model='gemini-3.5-flash-lite',
                    contents=propmt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SearchQuery,
                    )
                )
            
            except Exception as e:
                if t == 2:
                    api_results = {
                        "type": None,
                        "title": None,
                        "director": None,
                        "cast": None,
                        "country": None,
                        "release_year": None,
                        "listed_in": None
                    }
                    print("3번의 요청실패로 api_results를 None값으로 반환합니다.")
                    return api_results
                else:
                    print("error:", e)
                    print(f"60초후 다시 시도합니다... {t+1}/3")
                    time.sleep(61)
                    continue

            else:
                print("요청 성공")
                api_results = json.loads(response.text)
                return api_results

# pandas 정규표현식으로 필터 검색(결과 json으로 저장)

    def filtering(self, api_results):
        df_copy = self.df.copy()

        if api_results['type']:
            t = api_results['type']
            df_copy = df_copy[df_copy['type'].str.contains(t, case=False, na=False)]
        if api_results['title']:
            t = api_results['title']
            df_copy = df_copy[df_copy['title'].str.contains(t, case=False, na=False)]
        if api_results['director']:
            d = "|".join(api_results['director'])
            df_copy = df_copy[df_copy['director'].str.contains(d, case=False, na=False)]
        if api_results['cast']:
            c = "|".join(api_results['cast'])
            df_copy = df_copy[df_copy['cast'].str.contains(c, case=False, na=False)]
        if api_results['country']:
            c = api_results['country']
            df_copy = df_copy[df_copy['country'].str.contains(c, case=False, na=False)]
        if api_results['release_year']:
            r = api_results['release_year']
            if len(api_results['release_year']) == 1:
                df_copy = df_copy[df_copy['release_year'].isin(r)]
            elif len(api_results['release_year']) == 2:
                df_copy = df_copy[df_copy['release_year'].between(r[0], r[1])]
        if api_results['listed_in']:
            l = "|".join(api_results['listed_in'])
            df_copy = df_copy[df_copy['listed_in'].str.contains(l, case=False, na=False)]

        filter_results = df_copy.to_dict(orient="records")

        with open(ChatBot.PD_PATH, mode="w", encoding="utf-8") as f:
            json.dump(filter_results, f, indent=4, ensure_ascii=False)

        return filter_results

# 사용자 입력어 벡터화
    def input_norm(self, user_input):
        result = ollama.embed(model=ChatBot.MODEL, input=user_input)
        input_array = np.array(result['embeddings'][0], dtype=np.float32)
        input_norm = input_array / np.linalg.norm(input_array)

        if np.allclose(np.linalg.norm(input_norm), 1):
            return input_norm
        else:
            print("사용자 입력 벡터화가 실패했습니다. 다시 시도해 주세요.")

# 넷플릭스 전체 줄거리 벡터화
    def desc_save_npy(self):
        vectors = []
        batch = 0
        for n in range(0, len(self.df_desc), ChatBot.BATCH):
            batch = self.df_desc[n:n + ChatBot.BATCH]
            results = ollama.embed(model=ChatBot.MODEL, input=batch)
            vectors.extend(results['embeddings'])
            if len(self.df_desc) > len(vectors):
                print(f"임베딩중... {n}/{len(self.df_desc)}")
            else:
                print("임베딩 완료.")

        if len(self.df_desc) == len(vectors):
            print("줄거리 임베딩 완료.")
            np.save(ChatBot.DESC_NPY_PATH, vectors)
            return
        else:
            print("줄거리 임베딩 실패. 다시 시도하세요.")
            return self.desc_save_npy()

    def vector_check(self):
        if os.path.exists(ChatBot.DESC_NPY_PATH):
            saved = np.load(ChatBot.DESC_NPY_PATH)
            desc_array = np.array(saved, dtype=np.float32)
            desc_norm = desc_array / np.linalg.norm(desc_array, axis=1, keepdims=True)

            if np.allclose(np.linalg.norm(desc_norm, axis=1), 1):
                print("벡터화 완료.")
                return desc_norm
            else:
                print("벡터화 적합성 Fail. 임베딩을 다시 시도합니다.")
                return self.desc_save_npy()

        else:
            print("npy파일이 존재하지 않습니다. 임베딩을 곧 시작합니다.")
            time.sleep(2)
            return self.desc_save_npy()

# 사용자 입력 과 줄거리 코사인유사도 비교후 필터검색 결과에 붙여서 필터검색에서 코사인유사도 높은순으로 정렬. 필터 검색 결과가 없으면 벡터 검색의 상위 코사인 유사도로 추출
    def compare_norms(self, input_norm, desc_norm, filter_results):
        compare_data = desc_norm @ input_norm

        to_dict = {}
        for sid, score in zip(self.ids, compare_data):
            to_dict[sid] = float(score)

        if filter_results:
            for a in filter_results:
                a['score'] = to_dict[a['show_id']]

            search_results = sorted(filter_results, key=lambda x: x['score'] , reverse=True)[:10]

            with open(self.PD_PATH, mode="w", encoding="utf-8") as f:
                json.dump(search_results, f, indent=4, ensure_ascii=False)

        else:
            top_n = sorted(to_dict, key=lambda x: to_dict[x], reverse=True)[:10]
            search_results = [self.df[self.df['show_id'] == top_n[i]] for i in range(len(top_n))]
            search_results = pd.concat(search_results)
            search_results = search_results.to_dict(orient="records")



        return search_results

# Gemini api로 하이브리드 검색 결과를 사용자에게 출력
    def answer_gemini(self, search_results):
        propmt = (
            f"{search_results}의 데이터로 넷플릭스 스타일로 사용자에게 검색 결과를 5개정도만 출력을 해줘"
        )

        response = self.client.models.generate_content(
            model='gemini-3.5-flash-lite',
            contents=propmt,
    )
        print(response.text)

if __name__ == "__main__":
    c = ChatBot()
    while True:
        user_input = input("user: ")
        if user_input in ["q", "quit", "exit"]:
            break
        else:
            api_results = c.call_gemini(user_input)
            filter_results = c.filtering(api_results)
            input_norm = c.input_norm(user_input)
            desc_norm = c.vector_check()
            search_results = c.compare_norms(input_norm, desc_norm, filter_results)
            c.answer_gemini(search_results)