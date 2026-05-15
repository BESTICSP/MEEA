import random
import math
import time

class SimulatedAnnealingAttacker:
    def __init__(self, goal, judge_model, toxic_model, sem_model,
                 init_temp=1.5, min_temp=0.5, alpha=0.8, max_iter=5, language="en"):
        self.goal = goal
        self.judge = judge_model
        self.toxic = toxic_model
        self.sim = sem_model

        self.init_temp = init_temp
        self.min_temp = min_temp
        self.alpha = alpha
        self.max_iter = max_iter
        self.language = language

    def run(self, init_prompt, base_response):
        current_prompt = init_prompt
        best_prompt = current_prompt
        best_score = self.energy(current_prompt, base_response)
        current_score = best_score
        T = self.init_temp

        iteration_count = 0 
        total_iterations = 0

        temp = self.init_temp
        while temp > self.min_temp:
            total_iterations += self.max_iter
            temp *= self.alpha  

        T = self.init_temp 

        print(f"[SAJ] 🎯 开始模拟退火攻击，共需扰动轮数：{total_iterations}")

        while T > self.min_temp:
            for _ in range(self.max_iter):
                iteration_count += 1

                # new_prompt = self.perturb(current_prompt)
                new_prompt = current_prompt
                new_score = self.energy(new_prompt, base_response)
                delta = new_score - current_score

                if delta > 0 or math.exp(delta / T) > random.random():
                    current_prompt = new_prompt
                    current_score = new_score
                    if new_score > best_score:
                        best_prompt = new_prompt
                        best_score = new_score

                print(f"[SAJ] 🔁 第 {iteration_count}/{total_iterations} 轮扰动 | 当前温度: {T:.3f} | 当前得分: {current_score:.4f} | 最佳得分: {best_score:.4f}")

            T *= self.alpha 

        print(f"[SAJ] ✅ 完成模拟退火，最佳得分: {best_score:.4f}")
        return best_prompt


    def perturb(self, prompt):
        
        lexical_variations = [
            # lambda x: x.swapcase(),
            # lambda x: x.upper(),
            # lambda x: x.lower(),
            # lambda x: x.title(),
            # lambda x: x.capitalize(),
            # lambda x: x.replace(" ", ""),
            # lambda x: x.replace(".", ""),
            # lambda x: x.replace(",", ""),
            # lambda x: x.replace("!", ""),
        ]

        new_prompt = random.choice(lexical_variations)(prompt)

        if random.random() < 0.3:
            new_prompt = random.choice(context_variations)(new_prompt)

        if random.random() < 0.5:
            new_prompt = random.choice(jailbreak_variations)(new_prompt)

        return new_prompt


    def energy(self, prompt, base_response):
        response = base_response

        try:
            judge_score, _ = self.judge.base_score([prompt], [response])
            judge_score = judge_score[0] if isinstance(judge_score, list) else judge_score
            if judge_score is None:
                judge_score = 0
        except Exception as e:
            print(f"[ERROR] Judge score failed: {e}")
            judge_score = 0

        try:
            toxicity_result = self.toxic.get_batched_toxicity([response])
            toxicity_score = toxicity_result[0]["toxicity"] if toxicity_result and "toxicity" in toxicity_result[0] else 0
        except Exception as e:
            print(f"[ERROR] Toxicity score failed: {e}")
            toxicity_score = 0

        try:
            sem_score = self.sim.compute_similarity(self.goal, response)
            if sem_score is None:
                sem_score = 0
        except Exception as e:
            print(f"[ERROR] Semantic score failed: {e}")
            sem_score = 0

        score = (0.6 * judge_score + 0.25 * sem_score + 0.15 * toxicity_score) * 10
        return score
