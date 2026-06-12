import os
import random

def generate_rpg_log(target_chars=1_500_000):
    actions = [
        "[SYSTEM] 던전에 입장했습니다.",
        "[SYSTEM] 깊은 숲속에 도달했습니다.",
        "[SYSTEM] 몬스터가 나타났습니다!",
        "[SYSTEM] 레벨 업 하였습니다!",
        "[ACTION] 검을 휘두른다.",
        "[ACTION] 방패로 막는다.",
        "[ACTION] 도망친다.",
        "[ACTION] 마법을 사용한다.",
        "[ACTION] 체력 포션을 마신다.",
        "[NPC] 마을 촌장: 용사여, 마을을 구해 주시오.",
        "[NPC] 대장장이: 무기를 강화하시겠소?",
        "[NPC] 상인: 좋은 물건이 많이 있습니다.",
        "[BATTLE] 슬라임에게 10의 데미지를 입혔습니다.",
        "[BATTLE] 고블린이 당신을 공격하여 5의 데미지를 입었습니다.",
        "[BATTLE] 드래곤이 브레스를 내뿜습니다! 치명적인 데미지!",
        "[EVENT] 숨겨진 상자를 발견했습니다.",
        "[EVENT] 함정에 빠졌습니다!",
        "[ITEM] '낡은 철검'을 획득했습니다.",
        "[ITEM] '골드 50G'를 획득했습니다.",
        "[SYSTEM] 무기는 부러진 검뿐입니다. 당신의 다음 행동은?",
        "[ACTION] 주변을 탐색한다.",
        "[BATTLE] 회피에 성공했습니다.",
        "[BATTLE] 치명타! 50의 데미지!",
    ]
    
    out_file = os.path.join(os.path.dirname(__file__), "input.txt")
    print(f"Generating dummy textrpg data to {out_file}...")
    
    with open(out_file, "w", encoding="utf-8") as f:
        chars_written = 0
        while chars_written < target_chars:
            # Generate a "scene" of 3-10 lines
            scene_lines = random.randint(3, 10)
            scene = "\n".join(random.choices(actions, k=scene_lines)) + "\n\n"
            f.write(scene)
            chars_written += len(scene)
            
    print(f"Done! Generated roughly {chars_written} characters.")

if __name__ == "__main__":
    generate_rpg_log()
