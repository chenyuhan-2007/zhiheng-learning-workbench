import subprocess
import sys
import textwrap
import unittest
from pathlib import Path


class AppSmokeTest(unittest.TestCase):
    def test_four_requested_pages_load(self):
        app_path = (
            Path(__file__).resolve().parents[1] / "app.py"
        )
        script = textwrap.dedent(
            f"""
            from streamlit.testing.v1 import AppTest

            app = AppTest.from_file(
                {str(app_path)!r}, default_timeout=45
            ).run()
            assert not app.exception, app.exception
            pages = [
                "1. 资料校验与知识树",
                "2. 笔记本",
                "3. 智能练习与学习成长",
                "4. 资料中心",
                "5. 人工复核",
            ]
            assert app.sidebar.radio[0].options == pages
            for page in pages:
                app.sidebar.radio[0].set_value(page)
                app.run()
                assert not app.exception, (page, app.exception)
                page_markup = "\\n".join(
                    str(item.value) for item in app.markdown
                )
                page_title = page.split(". ", 1)[1]
                assert (
                    f'<div class="hero"><h1>{{page_title}}</h1></div>'
                    in page_markup
                )
                if page == "2. 笔记本":
                    assert any(
                        item.label == "下载知识树卡片"
                        for item in app.button
                    )
                    assert any(
                        item.label == "删除知识树"
                        for item in app.button
                    )
                if page == "4. 资料中心":
                    assert [item.label for item in app.tabs] == [
                        "资料库",
                        "上传文件",
                        "粘贴文字",
                    ]
                    assert any(
                        item.label == "删除资料"
                        for item in app.button
                    )
            all_options = "\\n".join(
                app.sidebar.radio[0].options
            )
            for removed in (
                "生成试卷题目",
                "题库管理",
                "大模型与智能体",
            ):
                assert removed not in all_options
            print("APP_FOUR_PAGES_OK")
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("APP_FOUR_PAGES_OK", completed.stdout)

    def test_create_subject_button_switches_current_subject(self):
        root = Path(__file__).resolve().parents[1]
        app_path = root / "app.py"
        test_db = (
            root
            / "runtime"
            / "app_subject_interaction_test.db"
        )
        script = textwrap.dedent(
            f"""
            from pathlib import Path
            import studyguard.db as db
            from streamlit.testing.v1 import AppTest

            db.DATABASE_PATH = Path({str(test_db)!r})
            db.DATABASE_PATH.unlink(missing_ok=True)
            app = AppTest.from_file(
                {str(app_path)!r}, default_timeout=45
            ).run()
            app.sidebar.text_input[0].set_value(
                "操作系统自动化测试"
            )
            app.sidebar.text_input[1].set_value("课程测试说明")
            app.sidebar.button[0].click()
            app.run()
            assert not app.exception, app.exception
            selected = int(app.sidebar.selectbox[0].value)
            subject = db.get_subject(selected)
            assert subject
            assert subject["name"] == "操作系统自动化测试"
            assert subject["description"] == "课程测试说明"
            print("SUBJECT_SWITCH_OK")
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        test_db.unlink(missing_ok=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("SUBJECT_SWITCH_OK", completed.stdout)

    def test_unified_single_and_double_upload_chain(self):
        root = Path(__file__).resolve().parents[1]
        app_path = root / "app.py"
        test_db = root / "runtime" / "app_unified_chain_test.db"
        script = textwrap.dedent(
            f"""
            from pathlib import Path
            import studyguard.db as db
            from streamlit.testing.v1 import AppTest

            db.DATABASE_PATH = Path({str(test_db)!r})
            db.DATABASE_PATH.unlink(missing_ok=True)
            app = AppTest.from_file(
                {str(app_path)!r}, default_timeout=60
            ).run()
            reference = next(
                item for item in app.text_area
                if item.label == "或粘贴参考资料"
            )
            reference.set_value(
                "云计算的主要特点包括按需自助服务、"
                "广泛网络接入和资源池化。"
            )
            start = next(
                item for item in app.button
                if item.label == "开始处理"
            )
            start.click()
            app.run()
            assert not app.exception, app.exception
            headings = "\\n".join(
                str(item.value) for item in app.markdown
            )
            assert "树状知识清单" in headings

            reference = next(
                item for item in app.text_area
                if item.label == "或粘贴参考资料"
            )
            note = next(
                item for item in app.text_area
                if item.label == "或粘贴个人笔记"
            )
            reference.set_value(
                "栈是后进先出的线性表。队列是先进先出的线性表。"
            )
            note.set_value("栈是先进先出的线性表。")
            start = next(
                item for item in app.button
                if item.label == "开始处理"
            )
            start.click()
            app.run()
            assert not app.exception, app.exception
            headings = "\\n".join(
                str(item.value) for item in app.markdown
            )
            assert "语义校验与人工复核" in headings
            assert "树状知识清单" not in headings
            review_button = next(
                item for item in app.button
                if item.label == "确认不一致"
            )
            review_button.click()
            app.run()
            generate = next(
                item for item in app.button
                if item.label == "复核完成，生成知识树"
            )
            generate.click()
            app.run()
            assert not app.exception, app.exception
            headings = "\\n".join(
                str(item.value) for item in app.markdown
            )
            assert "树状知识清单" in headings
            print("UNIFIED_CHAIN_OK")
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
        test_db.unlink(missing_ok=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("UNIFIED_CHAIN_OK", completed.stdout)

    def test_practice_growth_page_with_attempt_history(self):
        root = Path(__file__).resolve().parents[1]
        app_path = root / "app.py"
        test_db = root / "runtime" / "app_practice_ui_test.db"
        script = textwrap.dedent(
            f"""
            from pathlib import Path
            import studyguard.db as db
            from streamlit.testing.v1 import AppTest

            db.DATABASE_PATH = Path({str(test_db)!r})
            db.DATABASE_PATH.unlink(missing_ok=True)
            db.init_db()
            subject_id = db.list_subjects()[0]["id"]
            material_id = db.add_material(
                "栈与队列",
                "教材",
                "栈后进先出，队列先进先出。",
                subject_id=subject_id,
            )
            knowledge_id = db.add_knowledge(
                material_id,
                "栈",
                "栈是后进先出的线性表。",
                "栈只能在栈顶插入和删除。",
                status="已确认",
                subject_id=subject_id,
                importance="重点掌握",
            )
            question_id = db.add_practice_question(
                subject_id=subject_id,
                material_id=material_id,
                knowledge_id=knowledge_id,
                qtype="判断题",
                stem="栈是后进先出的线性表。",
                options=["正确", "错误"],
                answer="正确",
                explanation="栈在栈顶进出。",
                source_evidence="栈只能在栈顶插入和删除。",
                semantic_score=0.9,
                model_name="qwen-plus",
            )
            for correct, error_type in (
                (False, "概念混淆"),
                (False, "概念混淆"),
                (True, ""),
            ):
                db.record_practice_attempt(
                    question_id=question_id,
                    user_answer="正确" if correct else "错误",
                    is_correct=correct,
                    score=1.0 if correct else 0.0,
                    error_type=error_type,
                    duration_seconds=15,
                )
            app = AppTest.from_file(
                {str(app_path)!r}, default_timeout=60
            ).run()
            app.sidebar.radio[0].set_value(
                "3. 智能练习与学习成长"
            )
            app.run()
            assert not app.exception, app.exception
            headings = "\\n".join(
                str(item.value) for item in app.markdown
            )
            assert "智能练习与学习成长" in headings
            assert [item.label for item in app.tabs] == [
                "开始练习",
                "错题本",
                "学习成长",
            ]
            print("PRACTICE_UI_OK")
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        test_db.unlink(missing_ok=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("PRACTICE_UI_OK", completed.stdout)

    def test_experiment_dashboard_loads_separately(self):
        root = Path(__file__).resolve().parents[1]
        dashboard_path = root / "experiment_dashboard.py"
        script = textwrap.dedent(
            f"""
            from streamlit.testing.v1 import AppTest

            app = AppTest.from_file(
                {str(dashboard_path)!r}, default_timeout=45
            ).run()
            assert not app.exception, app.exception
            headings = "\\n".join(
                str(item.value) for item in app.markdown
            )
            assert "实验报告数据看板" in headings
            print("EXPERIMENT_DASHBOARD_OK")
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("EXPERIMENT_DASHBOARD_OK", completed.stdout)


if __name__ == "__main__":
    unittest.main()
